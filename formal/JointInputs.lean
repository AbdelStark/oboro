import OracleAddress

/-! Binding the context, descriptor, claims and ordered input row
preimages before indexed field challenges. -/

namespace JointInputs
open OracleAddress TranscriptHistory HashDependencies
open ExpansionMasks (octets byte scheme)
open ReachableColumns (get get_at)
noncomputable section

set_option maxHeartbeats 600000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

abbrev History := TranscriptHistory.Log Address
variable {t : Address → Digest} {db : History} {x : Address}

def u32 (v : ℕ) := List.ofFn fun i : Fin 32 => v.testBit i.val

structure Grid where
  exponent : Fin (2^32)
  digits : Fin 256
  input : Digest

def fields (i : ℕ) : List Grid → List Bool
  | [] => []
  | g::gs => u32 i ++ (u32 g.exponent.val ++ (byte g.digits.val ++
      (List.ofFn g.input ++ fields (i+1) gs)))

structure Context where
  registry : Digest
  request : Digest
  slot : Fin (2^32)
  offset : Fin (2^32)
  anchor : Digest
  rows : List Grid

def head (c : Context) : List Bool :=
  octets ("OBORO-OBPR2-context".toList.map Char.toNat) ++
  List.ofFn c.registry ++ u64 0 ++ List.ofFn c.request ++ u32 c.slot.val ++ u32 c.offset.val

def body (c : Context) := head c ++ (List.ofFn c.anchor ++
  (u32 c.rows.length ++ fields 0 c.rows))

theorem header (c : Context) : (head c).length = 8*163 := by
  simp only [head,List.length_append,List.length_ofFn,u32,u64]
  decide +kernel

theorem fields_size (i : ℕ) (rows : List Grid) : (fields i rows).length = 8*73*rows.length := by
  induction rows generalizing i with
  | nil => simp [fields]
  | cons g rows ih =>
    simp only [fields,List.length_append,u32,byte,List.length_ofFn,List.length_cons,ih]
    omega

theorem size (c : Context) : (body c).length = 8*(231+73*c.rows.length) := by
  simp only [body,List.length_append,header,List.length_ofFn,u32,fields_size]
  omega

theorem descriptor (c : Context) : get (body c) 163 = c.anchor :=
  get_at _ _ _ (header c) _

theorem row_at (pre : List Bool) (start i : ℕ) (rows : List Grid)
    (len : pre.length = 8*start) (j : Fin rows.length) :
    get (pre ++ fields i rows) (start + 73*j.val + 9) = (rows.get j).input := by
  induction rows generalizing pre start i with
  | nil => exact Fin.elim0 j
  | cons g rows ih =>
    cases j using Fin.cases with
    | zero =>
      let front := pre ++ u32 i ++ u32 g.exponent.val ++ byte g.digits.val
      have size : front.length = 8*(start+73*0+9) := by
        simp only [front,List.length_append,u32,byte,List.length_ofFn]
        omega
      simpa only [front,List.append_assoc,fields,List.get_cons_zero,Fin.val_zero] using
        (get_at _ _ (fields (i+1) rows) size g.input)
    | succ j =>
      let front := pre ++ u32 i ++ u32 g.exponent.val ++ byte g.digits.val ++ List.ofFn g.input
      have size : front.length = 8*(start+73) := by
        simp only [front,List.length_append,u32,byte,List.length_ofFn]
        omega
      have ok := ih front (start+73) (i+1) size j
      rw [show start+73+73*j.val+9 = start+73*j.succ.val+9 by rw [Fin.val_succ]; omega] at ok
      simpa only [front,List.append_assoc,fields,List.get_eq_getElem,Fin.val_succ,List.getElem_cons_succ] using ok

theorem row (c : Context) (j : Fin c.rows.length) :
    get (body c) (240+73*j.val) = (c.rows.get j).input := by
  let pre := head c ++ List.ofFn c.anchor ++ u32 c.rows.length
  have size : pre.length = 8*231 := by
    simp only [pre,List.length_append,header,List.length_ofFn,u32]
  have ok := row_at pre 231 0 c.rows size j
  rw [show 231+73*j.val+9 = 240+73*j.val by omega] at ok
  simpa only [pre,body,List.append_assoc] using ok

/-- An event supplied by the backwards chain makes its complete digest
payload available as a raw pointer. -/
def message (prev : Digest) (k : ℕ) (name : String) (value : Digest) : Event :=
  ⟨prev,k+1,octets ("data".toList.map Char.toNat),
    octets (name.toList.map Char.toNat),List.ofFn value⟩

theorem digest_at (prev : Digest) (k : ℕ) (name : String) (v : Digest) (n : ℕ)
    (len : (octets (name.toList.map Char.toNat)).length = 8*n) :
    get (message prev k name v).wire (100+n) = v := by
  let e := message prev k name v
  let pre := List.ofFn prev ++ u64 (k+1) ++ u64 (e.tag.length / 8) ++ e.tag ++
      u64 (e.label.length / 8) ++ e.label ++ u64 (e.data.length / 8)
  have size : pre.length = 8*(100+n) := by
    simp only [pre,List.length_append,List.length_ofFn,u64]
    have a : e.tag.length = 32 := by dsimp [e,message]; decide +kernel
    have b : e.label.length = 8*n := len
    omega
  simpa only [pre,e,message,Event.wire,sized,List.append_assoc,List.append_nil] using
    get_at _ _ [] size v

private theorem inside (bits : List Bool) {i n : ℕ} {u : Digest}
    (cut : i < n) (loc : get bits i = u) : u ∈ (List.range n).map (get bits) :=
  List.mem_map.mpr ⟨i,List.mem_range.mpr cut,loc⟩

private theorem slot (t : Address → Digest) (y : Address) :
    (scheme codec t).inputs y = ReachableColumns.pointers y.val := by
  exact (ExpansionMasks.inputs (c := codec) (t := t) (ExpansionMasks.classify codec) y).trans
    (congrArg ReachableColumns.pointers (show codec.wire y = y.val from rfl))

theorem linked {y z : Address} {v u : Digest} {i : ℕ}
    (after : (y,v) ∈ slice (scheme codec t) db x) (early : (z,u) ∈ db)
    (cut : i < 2^16) (loc : get y.val i = u) :
    (z,u) ∈ slice (scheme codec t) db x := by
  apply (mem_slice _).mpr
  refine .step ((mem_slice _).mp after) early (.inl ?_)
  rw [slot]
  exact inside _ cut loc

abbrev Read (P : Type) := Decoder Address Digest P
variable {P : Type}

/-- Requests remain in position order, including repeated digests. -/
def visit (ctx : Address) : ℕ → ℕ → (List Address → Read P) → Read P
  | 0, _, next => next []
  | n+1, i, next => .lookup (.raw (get ctx.val (240+73*i))) fun a =>
      visit ctx n (i+1) (fun xs => next (a.1::xs))

theorem visits (ctx : Address) (n i : ℕ) {rows : List Address} {next : List Address → Read P}
    {v : P} (size : rows.length = n)
    (sub : ∀ j : Fin rows.length, (rows.get j, get ctx.val (240+73*(i+j.val))) ∈ db)
    (ok : Runs (scheme codec t) db (next rows) v) :
    Runs (scheme codec t) db (visit ctx n i next) v := by
  induction rows generalizing i n next with
  | nil => subst n; exact ok
  | cons a rows ih =>
    subst n
    have mem : (a,get ctx.val (240+73*i)) ∈ db := by simpa using sub 0
    refine .lookup mem rfl ?_
    refine ih rows.length (i+1) (next := fun l => next (a::l)) rfl ?_ ok
    intro j
    have h := sub j.succ
    simpa only [List.get_eq_getElem,Fin.val_succ,List.getElem_cons_succ,Nat.add_assoc,
      Nat.add_comm 1] using h

structure Request where
  context : Address
  claims : Address
  count : ℕ

structure Bytes where
  context : Address
  frame : Address
  anchor : Address
  rows : List Address

def read (r : Request) (next : Bytes → Read P) : Read P :=
  .lookup (.raw (get r.context.val 113)) fun c =>
  .lookup (.raw (get r.claims.val 112)) fun f =>
  .lookup (.raw (get c.1.val 163)) fun a =>
    visit c.1 r.count 0 (fun rows => next ⟨c.1,f.1,a.1,rows⟩)

/-- Only records in the address log are usable. The continuation parses
the returned byte strings and decides whether they have the right type. -/
structure Attached (db : History) (r : Request) (b : Bytes) : Prop where
  context : (b.context,get r.context.val 113) ∈ db
  frame : (b.frame,get r.claims.val 112) ∈ db
  anchor : (b.anchor,get b.context.val 163) ∈ db
  size : b.rows.length = r.count
  inputs : ∀ i : Fin b.rows.length, (b.rows.get i,get b.context.val (240+73*i.val)) ∈ db

structure Visible (db : History) (r : Request) : Prop where
  context : ∃ v, (r.context,v) ∈ db
  claims : ∃ v, (r.claims,v) ∈ db

variable {b : Bytes} {r : Request}

theorem canonical (c : Context) {prev link u v : Digest} {k : ℕ}
    (hc : r.context.val = (message prev k "joint-context" u).wire)
    (hf : r.claims.val = (message link (k+1) "joint-claims" v).wire)
    (bytes : b.context.val = body c) (count : r.count = c.rows.length)
    (context : (b.context,u) ∈ db) (frame : (b.frame,v) ∈ db) (anchor : (b.anchor,c.anchor) ∈ db)
    (rows : List.Forall₂ (fun a g => (a,g.input) ∈ db) b.rows c.rows) :
    Attached db r b := by
  refine ⟨?_,?_,?_,rows.length_eq.trans count.symm,?_⟩
  · rw [hc, digest_at prev k "joint-context" u 13 (by decide +kernel)]
    exact context
  · rw [hf, digest_at link (k+1) "joint-claims" v 12 (by decide +kernel)]
    exact frame
  · rw [bytes,descriptor]
    exact anchor
  · intro j
    have lt : j.val < c.rows.length := rows.length_eq ▸ j.isLt
    rw [bytes,row c ⟨j.val,lt⟩]
    exact (List.forall₂_iff_get.mp rows).2 j.val j.isLt lt

theorem earlier (a : Attached db r b) (limit : r.count ≤ 32)
    (visible : Visible (slice (scheme codec t) db x) r) :
    Attached (slice (scheme codec t) db x) r b := by
  obtain ⟨_,hc⟩ := visible.context
  obtain ⟨_,hf⟩ := visible.claims
  have ctx := linked (i := 113) hc a.context (by decide) rfl
  refine ⟨ctx, linked (i := 112) hf a.frame (by decide) rfl,
    linked (i := 163) ctx a.anchor (by decide) rfl,a.size,?_⟩
  intro i
  have len := a.size
  exact linked (i := 240+73*i.val) ctx (a.inputs i) (by omega) rfl

theorem found {next : Bytes → Read P} {v : P} (a : Attached db r b)
    (ok : Runs (scheme codec t) db (next b) v) :
    Runs (scheme codec t) db (read r next) v := by
  refine .lookup a.context rfl (.lookup a.frame rfl (.lookup a.anchor rfl ?_))
  exact visits _ r.count 0 a.size (by simpa only [Nat.zero_add] using a.inputs) ok

private theorem raw {u : Digest} {next : Record Address Digest → Read P} {v : P}
    (h : Runs (scheme codec t) db (.lookup (.raw u) next) v) :
    ∃ a : Address, (a,u) ∈ db ∧ Runs (scheme codec t) db (next (a,u)) v := by
  cases h with
  | @lookup _ _ a _ mem ref ok =>
    rcases a with ⟨a,y⟩
    change y = u at ref
    subst y
    exact ⟨a,mem,ok⟩

theorem visited (ctx : Address) (n i : ℕ) {next : List Address → Read P} {v : P}
    (ok : Runs (scheme codec t) db (visit ctx n i next) v) :
    ∃ rows : List Address, rows.length = n ∧
      (∀ j : Fin rows.length, (rows.get j,get ctx.val (240+73*(i+j.val))) ∈ db) ∧
      Runs (scheme codec t) db (next rows) v := by
  induction n generalizing i next with
  | zero => exact ⟨[],rfl,fun j => Fin.elim0 j,ok⟩
  | succ n ih =>
    rw [visit] at ok
    obtain ⟨a,mem,rest⟩ := raw ok
    obtain ⟨rows,len,sub,fin⟩ := ih (i+1) rest
    refine ⟨a::rows,congrArg Nat.succ len,?_,fin⟩
    intro j
    cases j using Fin.cases with
    | zero => simpa only [List.get_cons_zero,Fin.val_zero,Nat.add_zero] using mem
    | succ j =>
      simpa only [List.get_eq_getElem,Fin.val_succ,List.getElem_cons_succ,Nat.add_assoc,
        Nat.add_comm 1] using sub j

theorem decoded {next : Bytes → Read P} {v : P}
    (ok : Runs (scheme codec t) db (read r next) v) :
    ∃ b, Attached db r b ∧ Runs (scheme codec t) db (next b) v := by
  unfold read at ok
  obtain ⟨c,hc,rest⟩ := raw ok
  obtain ⟨f,hf,rest⟩ := raw rest
  obtain ⟨a,ha,rest⟩ := raw rest
  obtain ⟨rows,len,sub,fin⟩ := visited c r.count 0 rest
  refine ⟨⟨c,f,a,rows⟩,⟨hc,hf,ha,len,?_⟩,fin⟩
  simpa only [Nat.zero_add] using sub

def gather : List Request → (List Bytes → Read P) → Read P
  | [], next => next []
  | r::rs, next => read r fun b => gather rs (fun bs => next (b::bs))

variable {rs : List Request} {bs : List Bytes}

theorem gather_iff {next : List Bytes → Read P} {v : P} :
    Runs (scheme codec t) db (gather rs next) v ↔
      ∃ output, List.Forall₂ (Attached db) rs output ∧
        Runs (scheme codec t) db (next output) v := by
  induction rs generalizing next with
  | nil =>
    constructor
    · exact fun h => ⟨[],.nil,h⟩
    · rintro ⟨output,h,ok⟩
      cases h
      exact ok
  | cons r rs ih =>
    rw [gather]
    constructor
    · intro h
      obtain ⟨b,a,ok⟩ := decoded h
      obtain ⟨out,rest,last⟩ := ih.mp ok
      exact ⟨b::out,.cons a rest,last⟩
    · rintro ⟨out,h,ok⟩
      cases h with
      | @cons _ b _ out a rest => exact found a (ih.mpr ⟨out,rest,ok⟩)

theorem localize (a : List.Forall₂ (Attached db) rs bs)
    (visible : ∀ r ∈ rs, r.count ≤ 32 ∧ Visible (slice (scheme codec t) db x) r) :
    List.Forall₂ (Attached (slice (scheme codec t) db x)) rs bs := by
  induction a with
  | nil => exact .nil
  | cons h _ ih =>
    obtain ⟨small,seen⟩ := visible _ List.mem_cons_self
    exact .cons (earlier h small seen) (ih (fun r hr => visible r (List.mem_cons_of_mem _ hr)))

/-- On a collision-free extension, a partial history can never be
reinterpreted with different input bytes. -/
theorem immutable {e : History} {other : List Bytes}
    (fn : Functional db) (safe : ¬ (scheme codec t).Collides db)
    (sub : e ⊆ db) (a : List.Forall₂ (Attached e) rs bs)
    (b : List.Forall₂ (Attached db) rs other) : bs = other := by
  let c := gather rs Decoder.done
  have early : Runs (scheme codec t) e c bs := gather_iff.mpr ⟨bs,a,.done _⟩
  have late : Runs (scheme codec t) db c other := gather_iff.mpr ⟨other,b,.done _⟩
  exact Runs.unique _ fn safe (Runs.grow _ early sub) late

end
end JointInputs
