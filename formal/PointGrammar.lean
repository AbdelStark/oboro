import MixGrammar

/-! The 29 coefficients, middle check and evaluation challenge
between the grouped mixing stream and the product rounds. -/

namespace PointGrammar
open OracleAddress TranscriptHistory HashDependencies CheckpointCovers
open M31Tower IndexedClaims ProductGrammar CircleSpace
open IndexedSteps (dot)
open MixGrammar (Segment Placed)
open ExpansionMasks (octets scheme)
noncomputable section

set_option maxHeartbeats 600000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {t : Address → Digest} {db past : History} {k : ℕ} {prev : Digest}
variable {g : Grammar t} {tile : Fin 336}

section
open Polynomial
variable {K : Type} [Field K]

def polynomial (v : Fin 29 → K) := ∑ i, C (v i) * X^i.val

theorem coeff (v : Fin 29 → K) (j : Fin 29) : (polynomial v).coeff j.val = v j := by
  simp [polynomial,Fin.val_inj]

theorem bound (v : Fin 29 → K) : (polynomial v).natDegree ≤ 28 := by
  apply natDegree_le_iff_coeff_eq_zero.mpr
  intro m hm
  rw [polynomial,finsetSum_coeff]
  apply Finset.sum_eq_zero
  intro i _
  rw [coeff_C_mul_X_pow]
  split <;> first | rfl | omega

theorem value (v : Fin 29 → K) (z : K) :
    (polynomial v).eval z = ∑ i, v i * z^i.val := by
  simp [polynomial, eval_finsetSum]
end

abbrev Words := Fin 29 → E16

def label := octets ("indexed-point".toList.map Char.toNat)
def payload (v : Words) (j : Fin (29*512)) : Bool :=
  FieldDraw.wire (v ⟨j.val/512,by omega⟩) ⟨j.val%512,by omega⟩

def message (c : Digest) (n : ℕ) (v : Words) : Event :=
  ⟨c,n+1,octets ("data".toList.map Char.toNat),
    octets ("indexed-polynomial".toList.map Char.toNat), List.ofFn (payload v)⟩

theorem label_ok : Valid label := by unfold Valid; decide +kernel

theorem message_ok (c : Digest) (k : ℕ) (v : Words) (room : k+1 < 2^64) :
    (message c k v).valid := by
  refine ⟨room, ?_, ?_, ?_⟩
  · change Valid (octets ("data".toList.map Char.toNat))
    unfold Valid
    decide +kernel
  · change Valid (octets ("indexed-polynomial".toList.map Char.toNat))
    unfold Valid
    decide +kernel
  · simp only [message,Valid,List.length_ofFn]
    decide

/-- A noncanonical word cannot pass the full preimage comparison. -/
def decode (x : Address) : Words := fun i =>
  (FieldDraw.fromWire (ReachableColumns.get x.val (118 + 64 * i.val))).getD 0

theorem at_word (start : List Bool) (size : start.length = 8*118) (v : Words) (i : Fin 29) :
    ReachableColumns.get (start ++ List.ofFn (payload v)) (118+64*i.val) =
      FieldDraw.wire (v i) := by
  funext j
  have off : start.length ≤ 8*(118+64*i.val)+j.val := by omega
  have h : 8*(118+64*i.val)+j.val-start.length = 512*i.val+j.val := by omega
  have len : 512*i.val+j.val < 29*512 := by omega
  rw [ReachableColumns.get, List.getElem?_drop, List.getElem?_append_right off,
      h, List.getElem?_ofFn, dite_eq_left len, Option.getD_some, payload]
  have ix : (⟨(512*i.val+j.val)/512,by omega⟩ : Fin 29) = i := Fin.ext (by dsimp; omega)
  have jx : (⟨(512*i.val+j.val)%512,by omega⟩ : Fin 512) = j := Fin.ext (by dsimp; omega)
  rw [ix,jx]

theorem recovered (c : Digest) (n : ℕ) (v : Words) (x : Address)
    (eq : x.val = (message c n v).wire) : decode x = v := by
  let e := message c n v
  let start := List.ofFn c ++ u64 (n+1) ++ u64 (e.tag.length / 8) ++ e.tag ++
      u64 (e.label.length / 8) ++ e.label ++ u64 (e.data.length / 8)
  have size : start.length = 8 * 118 := by
    simp only [start, List.length_append, List.length_ofFn, u64]
    change 512 + 64 + 64 + (octets ("data".toList.map Char.toNat)).length + 64 +
      (octets ("indexed-polynomial".toList.map Char.toNat)).length + 64 = 8*118
    decide +kernel
  have rep : x.val = start ++ List.ofFn (payload v) := by
    rw [eq]
    simp only [start, e, Event.wire, message, sized, List.append_assoc, List.append_nil]
  funext i
  rw [decode,rep,at_word start size,FieldDraw.wire_decode,Option.getD_some]

def word (c : Digest) (n : ℕ) (x : Address) : Option Words :=
  if n+1 < 2^64 ∧ x.val = (message c n (decode x)).wire then some (decode x) else none

theorem exact (x : Address) (v : Words) :
    word prev k x = some v ↔ k+1 < 2^64 ∧ x.val = (message prev k v).wire := by
  constructor
  · intro h
    rw [word] at h
    split at h
    · cases h; assumption
    · contradiction
  · rintro ⟨step,eq⟩
    rw [word,recovered prev k v x eq,ite_eq_left ⟨step,eq⟩]

variable {u : Address} {h : Digest} {v : Words}

theorem extend (chain : Chain t db k prev past)
    (ok : word prev k u = some v) (seen : (u,h) ∈ db) :
    Chain t db (k+1) h (past ++ [(u,h)]) := by
  obtain ⟨step,eq⟩ := (exact u v).mp ok
  have valid := message_ok prev k v step
  have bind : u = frame _ valid := Subtype.ext eq
  subst u
  exact .step chain _ valid rfl rfl (by dsimp only [message]; decide +kernel)
    (by dsimp only [message]; decide +kernel) _ seen

variable {I J : Type} [Fintype I] [Fintype J] {n : ℕ}

/-- The true product tables are fixed functions of the evaluation point. -/
structure Tables (I J : Type) [Fintype I] [Fintype J] (n : ℕ) where
  row : I → Bool
  bits : J → I → Bool
  x : I → E16
  w : J → Polynomial E16
  m : J → Polynomial E16
  reported : J → E16
  degree : ∀ j, (w j).natDegree ≤ 14 ∧ (m j).natDegree ≤ 14
  left : E16 → Coeff E16 n
  right : E16 → Coeff E16 n
  bind : ∀ z, (honestQ row bits x w m).eval z = dot (left z) (right z)

variable {a : Tables I J n}

def errors (a : Tables I J n) : J → E16 :=
  fun j => a.reported j - groupSum (a.w j) (a.m j)

def discrepancy (a : Tables I J n) := mix a.row a.bits (errors a) a.x

def Middle (a : Tables I J n) (v : Words) := v 14 = mix a.row a.bits a.reported a.x

def probe (t : Address → Digest) (a : Tables I J n) (v : Words) (ok : Middle a v) :=
  point (scheme codec t) FieldDraw.encode a.row a.bits a.x a.w a.m a.reported
    (polynomial v) a.degree (bound v) ((coeff v 14).trans ok)

def product (t : Address → Digest) (a : Tables I J n) (v : Words)
    (z : E16) (c : Digest) (k : ℕ) : Segment t :=
  fun addr more => ProductGrammar.scan t addr n (a.left z) (a.right z)
    ((polynomial v).eval z) c k more

open Classical in
def segment (t : Address → Digest) (a : Tables I J n) (prev : Digest) (k : ℕ) : Segment t
  | _, [] => none
  | addr, (u,h)::rest => (word prev k u).bind fun v =>
    if ok : Middle a v then
      if rest = [] then
        if fieldKey .sumcheck label h (k+1) addr then some (probe t a v ok) else none
      else do
        let (z,w,j,tail) ← FieldDraw.consume OracleAddress.wire .sumcheck label h (k+1) [] rest
        product t a v z w j addr tail
    else none

variable {used : History} {z : E16} {last : Digest} {j : ℕ}

theorem advance (chain : Chain t db k prev past)
    (inst : Placed g tile db past (segment t a prev k))
    (live : Replay (parser g) db (discrepancy a ≠ 0))
    (msg : word prev k u = some v) (mem : (u,h) ∈ db) (ok : Middle a v)
    (r : Round .sumcheck label h (k+1) used z last j) (sub : used ⊆ db) :
    Chain t db j last (past ++ [(u,h)] ++ used) ∧
    Installed g tile db (past ++ [(u,h)] ++ used) (a.left z) (a.right z)
      ((polynomial v).eval z) last j ∧
    Replay (parser g) db ((polynomial v).eval z ≠ dot (a.left z) (a.right z)) := by
  have after := extend chain msg mem
  have draw : Draw (parser g) db (probe t a v ok) FieldDraw.encode z := by
    apply r.record (i := tile) after label_ok sub _ (fun _ _ _ _ f => f)
    intro addr y key seen
    apply inst _ addr _ (by simp [mem]) ⟨y,seen⟩
    simp only [segment,msg,Option.bind_some,ok,↓reduceDIte,↓reduceIte,key]
  refine ⟨extend_fields after label_ok r.frames sub, ?_, ?_⟩
  · intro more addr p extra seen hit
    rw [List.append_assoc,List.append_assoc,List.singleton_append]
    apply inst _ addr _ (List.cons_subset.mpr ⟨mem,List.append_subset.mpr ⟨sub,extra⟩⟩) seen
    have ne : used ++ more ≠ [] := by simp [r.nonempty]
    simp only [segment,msg,Option.bind_some,ok,ne,↓reduceDIte,↓reduceIte,r.read more]
    exact hit
  · obtain ⟨y,rec,limb⟩ := draw
    rw [← a.bind]
    exact .step live rec (fun _ guard eq => guard ⟨z,limb,eq⟩)

theorem prefix_replay {p : Probe (scheme codec t)} {more : History} {addr : Address}
    (chain : Chain t db k prev past)
    (inst : Placed g tile db past (segment t a prev k))
    (live : Replay (parser g) db (discrepancy a ≠ 0))
    (sub : more ⊆ db) (hit : segment t a prev k addr more = some p) :
    Replay (parser g) db (p.pre db) := by
  match more with
  | [] => simp [segment] at hit
  | (u,h)::rest =>
    obtain ⟨mem,extra⟩ := List.cons_subset.mp sub
    rw [segment] at hit
    obtain ⟨v,msg,step⟩ := Option.bind_eq_some_iff.mp hit
    split at step
    · next ok =>
      split at step
      · split at step
        · cases step
          exact live
        · contradiction
      · obtain ⟨⟨z,w,j,tail⟩,read,hit'⟩ := Option.bind_eq_some_iff.mp step
        obtain ⟨used,rfl,hf,hs,hm⟩ := (FieldDraw.specification _).mp read
        obtain ⟨known,left⟩ := List.append_subset.mp extra
        obtain ⟨after,placed,wrong⟩ :=
          advance chain inst live msg mem ok (used := used) (z := z) ⟨hf,hs,hm⟩ known
        exact ProductGrammar.prefix_replay after placed wrong left hit'
    · contradiction

/-- The outgoing chain includes the polynomial message, every evaluation
block and the product segment in chronological order. -/
theorem rounds {zs : List E16} {a : Tables I J zs.length}
    {log : History} {out : Digest} {m : ℕ} {finalValue : E16}
    (chain : Chain t db k prev past)
    (inst : Placed g tile db past (segment t a prev k))
    (live : Replay (parser g) db (discrepancy a ≠ 0))
    (sub : (u,h)::(used ++ log) ⊆ db)
    (msg : word prev k u = some v) (ok : Middle a v)
    (r : Round .sumcheck label h (k+1) used z last j)
    (sent : Sent log last j zs ((polynomial v).eval z) finalValue out m) :
    Replay (parser g) db ((polynomial v).eval z ≠ dot (a.left z) (a.right z)) ∧
    ProductReplay.Checks (parser g) db FieldDraw.encode M31Tower.two zs
      (a.left z) (a.right z) ((polynomial v).eval z) finalValue ∧
    Chain t db m out (past ++ (u,h)::(used ++ log)) := by
  simp only [List.cons_subset,List.append_subset] at sub
  obtain ⟨after,placed,wrong⟩ := advance chain inst live msg sub.1 ok r sub.2.1
  obtain ⟨checks,full⟩ := ProductGrammar.checks sent after placed sub.2.2
  exact ⟨wrong,checks,by simpa only [List.append_assoc,List.cons_append,List.nil_append] using full⟩

section
open GroupedPoint (Cells Challenges Schedule wAt maskAt source alpha bits lambdaAt multiplier)
open ProductReplay (selectorTable products)
open RowBindings (Index)

variable {positions width : ℕ} {R : Type} (lo hi pos : List E16)
    (slot : Option (Fin positions) ↪ Index pos.length)
    (sched : Index pos.length → R → Schedule)
    (w : Fin 8 → Index hi.length → Index lo.length → Index width → E16)
    (inputs : Index pos.length → Fin 8 → Index width → E16)
    (rank : Index pos.length → Index (lo++hi).length → R)

local notation "W" => wAt (lo++hi) pos slot (source pos lo hi w inputs)
local notation "M" => maskAt (lo++hi) pos slot rank sched
local notation "Vars" => Challenges (List.length (lo++hi)) (Fin positions)
local notation "Grid" => Cells (List.length (lo++hi)) (Fin positions)

variable (reported : Cells (lo++hi).length (Fin positions) → E16)

def indexed (x : Vars → E16) : Tables Vars Grid ((lo++hi)++pos).length where
  row := Sum.isLeft
  bits := bits
  x := x
  w := W
  m := M
  reported := reported
  degree := GroupedPoint.bounds pos slot sched lo hi w inputs rank
  left z := selectorTable (lo++hi) pos (alpha x) (lambdaAt x slot) rank
    (fun p j => multiplier x (sched p j) z)
  right z := products lo hi pos z w inputs
  bind z := by
    rw [GroupedPoint.point_dot, GroupedPoint.product_table]

local notation "A" => indexed lo hi pos slot sched w inputs rank reported
local notation "D" => errors (A 0)

theorem nonzero (wrong : ∃ j, reported j ≠ groupSum (W j) (M j)) :
    ∃ j, D j ≠ 0 := by
  obtain ⟨j,bad⟩ := wrong
  refine ⟨j, ?_⟩
  simp only [errors,indexed]
  exact sub_ne_zero.mpr bad

theorem constant (x : Vars → E16) : errors (A x) = D := by
  funext j
  simp only [errors,indexed]

theorem residual (x : Vars → E16) :
    discrepancy (A x) = mix Sum.isLeft bits D x := by
  rw [discrepancy,constant]
  rfl


def begin (t : Address → Digest) (prev : Digest) (k : ℕ) :=
  MixGrammar.segment (MixGrammar.indexed lo.length D) (fun x => segment t (A x))
    (MixGrammar.order (lo++hi).length positions) [] 0 prev k

theorem before {p : Probe (scheme codec t)} {more : History} {addr : Address}
    (chain : Chain t db k prev past)
    (inst : Placed g tile db past
      (begin lo hi pos slot sched w inputs rank reported t prev k))
    (wrong : ∃ j, D j ≠ 0)
    (sub : more ⊆ db)
    (hit : begin lo hi pos slot sched w inputs rank reported t prev k addr more = some p) :
    Replay (parser g) db (p.pre db) := by
  rw [begin,MixGrammar.segment] at hit
  obtain ⟨out,read,continued⟩ := Option.bind_eq_some_iff.mp hit
  have proof := MixGrammar.indexed_prefix chain inst wrong sub read
  cases out with
  | ask =>
    cases continued
    exact proof
  | finish x h m rest =>
    obtain ⟨consumed,rfl,history,placed,live⟩ := MixGrammar.finish MixGrammar.all proof
    apply prefix_replay (a := A x) history placed _ (List.append_subset.mp sub).2 continued
    rw [residual]
    exact live

theorem after [Fintype R] [DecidableEq R]
    {prefixLog log : History} {c out : Digest} {s m : ℕ} {x : Vars → E16} {finalValue : E16}
    (chain : Chain t db k prev past)
    (inst : Placed g tile db past
      (begin lo hi pos slot sched w inputs rank reported t prev k))
    (wrong : ∃ j, D j ≠ 0)
    (sub : prefixLog ++ (u,h)::(used ++ log) ⊆ db)
    (streams : MixGrammar.Sent (MixGrammar.indexed lo.length D) x
      (MixGrammar.order (lo++hi).length positions) prefixLog prev k c s)
    (msg : word c s u = some v) (ok : Middle (A x) v)
    (r : Round .sumcheck label h (s+1) used z last j)
    (sent : Sent log last j ((lo++hi)++pos) ((polynomial v).eval z) finalValue out m) :
    Replay (parser g) db (OpeningReplay.Failure (ProductReplay.weights lo hi z w)
      (ProductReplay.vector lo pos z inputs) finalValue
      (ProductReplay.factor (lo++hi) pos (alpha x) (lambdaAt x slot) rank
        (fun p j => multiplier x (sched p j) z))) ∧
    Chain t db m out (past ++ prefixLog ++ (u,h)::(used ++ log)) := by
  obtain ⟨history,placed,live⟩ :=
    MixGrammar.complete chain inst wrong sub streams
  have loss : Replay (parser g) db (discrepancy (A x) ≠ 0) := by
    rw [residual]
    exact live
  obtain ⟨initial,checks,full⟩ := rounds history placed loss
    (List.append_subset.mp sub).2 msg ok r sent
  simp only [indexed] at initial checks
  exact ⟨ProductReplay.terminal lo hi pos z w inputs (alpha x) (lambdaAt x slot)
    rank (fun p j => multiplier x (sched p j) z) initial checks, full⟩
end

end
end PointGrammar
