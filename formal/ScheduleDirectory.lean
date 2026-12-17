import RankedFactors

/-! The two levels of schedule interning, the remap into tile order and
the receiver's reversed dot product on the exact width and start mask. -/
namespace ScheduleDirectory
open Finset GroupedPoint FrozenDecoder
open M31Tower (E16)
open CausalEvaluation (Coordinates)
open DecodedProjection (Tile)
open TableShape (Assignment geometry)
noncomputable section
set_option maxHeartbeats 550000
set_option maxRecDepth 8192

/-- Width and nonzero mask, both encoded from zero. The decoder also
rejects groups wider than four. Dropping that test here gives a superset. -/
abbrev Key := Σ w : Fin 15, Fin (2^(w.val+1)-1)

theorem capacity : Fintype.card Key = 65519 := by
  rw [Fintype.card_sigma]
  simp only [Fintype.card_fin, Fin.sum_univ_succ, Fin.sum_univ_zero]
  decide

/-- Extensional first-occurrence lookup for the ordered entry vector. -/
def intern (d : List Key) (k : Key) : List Key × ℕ :=
  if k ∈ d then (d,d.idxOf k) else (d ++ [k],d.length)

theorem push (d : List Key) (k : Key) (ok : d.Nodup) :
    d <+: (intern d k).1 ∧ (intern d k).1.Nodup ∧
    (intern d k).1[(intern d k).2]? = some k ∧ (intern d k).2 < 65519 := by
  have bound : d.length ≤ 65519 := ok.length_le_card.trans_eq capacity
  unfold intern
  split
  · next h =>
    exact ⟨List.prefix_refl _, ok, List.getElem?_idxOf h,
      (List.idxOf_lt_length_iff.mpr h).trans_le bound⟩
  · next h =>
    have nodup : (d ++ [k]).Nodup := by
      simp only [List.nodup_append]
      exact ⟨ok,by simp,fun a ha b hb eq => h (by simpa [List.mem_singleton.mp hb,eq] using ha)⟩
    refine ⟨⟨[k], rfl⟩, nodup, ?_, ?_⟩
    · simp
    · have length := nodup.length_le_card.trans_eq capacity
      simpa using length

theorem kept {d e : List Key} (pre : d <+: e) {n : ℕ} {k : Key}
    (read : d[n]? = some k) : e[n]? = some k := by
  obtain ⟨tail,rfl⟩ := pre
  rw [List.getElem?_append_left,read]
  exact List.getElem?_eq_some_iff.mp read |>.choose

def pack (d : List Key) : List Key → List Key × List ℕ
  | [] => (d,[])
  | k::ks =>
    let step := intern d k
    let later := pack step.1 ks
    (later.1,step.2 :: later.2)

theorem ordered (d ks : List Key) (ok : d.Nodup) :
    d <+: (pack d ks).1 ∧ (pack d ks).1.Nodup ∧
      (pack d ks).2.map (fun i => (pack d ks).1[i]?) = ks.map some := by
  induction ks generalizing d with
  | nil => exact ⟨List.prefix_refl _,ok,rfl⟩
  | cons k ks ih =>
    obtain ⟨pre,nodup,read,_⟩ := push d k ok
    obtain ⟨suf,unique,eq⟩ := ih _ nodup
    refine ⟨pre.trans suf,unique,?_⟩
    simp only [pack,List.map_cons,kept suf read,eq]

def index (d ks : List Key) (n : ℕ) := ((pack d ks).2[n]?).getD 0

theorem read_id {d ks : List Key} (ok : d.Nodup) {n : ℕ} {k : Key}
    (member : ks[n]? = some k) :
    (pack d ks).1[index d ks n]? = some k ∧ index d ks n < 65519 := by
  obtain ⟨_,nd,h⟩ := ordered d ks ok
  have eq := congrArg (fun l : List (Option Key) => l[n]?) h
  simp only [List.getElem?_map,member,Option.map_some] at eq
  have found : (pack d ks).1[index d ks n]? = some k := by
    unfold index
    cases e : (pack d ks).2[n]? <;> simp [e] at eq ⊢
    exact eq
  exact ⟨found, (List.getElem?_eq_some_iff.mp found).choose.trans_le
    (nd.length_le_card.trans_eq capacity)⟩

/-- All rank keys in a chunk are first interned against an empty
directory. Only its entries are remapped into the accumulated directory. -/
def entries (chunk : List Key) := (pack [] chunk).1
def remap (prior chunk : List Key) (n : ℕ) :=
  index prior (entries chunk) (index [] chunk n)

theorem twice {prior chunk final : List Key} (ok : prior.Nodup)
    (later : (pack prior (entries chunk)).1 <+: final)
    {n : ℕ} {k : Key} (member : chunk[n]? = some k) :
    final[remap prior chunk n]? = some k ∧
    index [] chunk n < 65519 ∧ remap prior chunk n < 65519 := by
  obtain ⟨one,a⟩ := read_id (d := []) (by simp) member
  obtain ⟨two,b⟩ := read_id ok one
  exact ⟨kept later two,a,b⟩

def join (d : List Key) (chunk : List Key) := (pack d (entries chunk)).1

theorem suffix (chunks : List (List Key)) (d : List Key) (ok : d.Nodup) :
    d <+: chunks.foldl join d ∧ (chunks.foldl join d).Nodup := by
  induction chunks generalizing d with
  | nil => exact ⟨List.prefix_refl _,ok⟩
  | cons head more ih =>
    obtain ⟨left,step,_⟩ := ordered d (entries head) ok
    obtain ⟨right,final⟩ := ih _ step
    exact ⟨left.trans right,final⟩

def directory (chunks : List (List Key)) := chunks.foldl join []

/-- A position is located by its worker and the offset of its first
local rank in that worker's ordered sequence of schedule keys. -/
def lookup (chunks : List (List Key)) (worker offset : ℕ) :=
  remap (directory (chunks.take worker)) (chunks[worker]?.getD []) offset

theorem lookup_ok {chunks : List (List Key)} {i j : ℕ} {chunk : List Key}
    (worker : chunks[i]? = some chunk) {k : Key} (key : chunk[j]? = some k) :
    (directory chunks)[lookup chunks i j]? = some k ∧ lookup chunks i j < 65519 := by
  have prior : (directory (chunks.take i)).Nodup := (suffix _ [] (by simp)).2
  have next : (join (directory (chunks.take i)) chunk).Nodup :=
    (ordered _ _ prior).2.1
  have later : join (directory (chunks.take i)) chunk <+: directory chunks := by
    obtain ⟨len,eq⟩ := List.getElem?_eq_some_iff.mp worker
    conv_rhs =>
      unfold directory
      rw [← List.take_append_drop i chunks,List.foldl_append,List.drop_eq_getElem_cons len,eq,
        List.foldl_cons]
    exact (suffix _ _ next).1
  unfold lookup
  rw [worker,Option.getD_some]
  have result := twice prior later key
  exact ⟨result.1,result.2.2⟩

def width (k : Key) := k.1.val + 1
def starts (k : Key) :=
  ((List.range 15).filter (fun j => (k.2.val+1).testBit j)).toArray

/-- Select the last set bit at or below j. The omitted prefix and the
positions beyond width are absent, even when bit zero is unset. -/
def decode (k : Key) : Schedule := fun j => do
  guard (j.val < width k)
  let a ← (starts k).foldl (fun prev i => if i ≤ j.val then some i else prev) none
  guard (a ≤ j.val)
  start a

theorem packed {s : Source} {r : Reading} {u : Fin 8193} {g : PackingWire.Group}
    (live : u.val < 8192) (member : r.packed.groups[u.val]? = some g)
    {k : Key} (size : width k = s.digits+r.digits-1) (bits : starts k = g.starts) :
    decode k = mask s r u := by
  funext j
  simp only [decode,FrozenDecoder.mask,PackingWire.groupStart,size,bits,member,guard,live,ite_true]
  split <;> rfl

section
variable {K P : Type} [Field K] (rows : List K) (x : Challenges rows.length P → K) (z : K)

def shifted (a : K) : ℕ → K
  | 0 => a
  | i+1 => shifted a i * 128

theorem shift (a : K) (n : ℕ) : shifted a n = a * 128^n := by
  induction n with
  | zero => simp [shifted]
  | succ n ih => rw [shifted,ih,pow_succ,mul_assoc]

def coeff (s : Schedule) (i : Fin 15) : K :=
  match s i.rev with
  | none => 0
  | some g => shifted (gamma x g) (i.rev.val - offset g)

def dot (s : Schedule) := ∑ i : Fin 15, coeff rows x s i * z^i.val

theorem reversed_dot (s : Schedule) :
    dot rows x z s = RankedFactors.evalMask rows x z s := by
  symm
  refine Fintype.sum_equiv Fin.revPerm _ _ fun j => ?_
  have rev : j.rev.val = 14-j.val := by rw [Fin.val_rev]; omega
  simp only [Fin.revPerm_apply,coeff,Fin.rev_rev,rev]
  cases s j <;> simp [shift]

def values (chunks : List (List Key)) (id : ℕ) :=
  (((directory chunks)[id]?).map (fun k => dot rows x z (decode k))).getD 0

theorem get {chunks : List (List Key)} {i j : ℕ} {chunk : List Key}
    (worker : chunks[i]? = some chunk) {k : Key} (key : chunk[j]? = some k) :
    values rows x z chunks (lookup chunks i j) =
      RankedFactors.evalMask rows x z (decode k) := by
  rw [values, (lookup_ok worker key).1, Option.map_some, Option.getD_some, reversed_dot]
end

/-- The only offset passed to the second remap is the chunk's index
for the original local rank. A repeated key need not have the same rank. -/
structure Address (positions : ℕ) where
  chunks : List (List Key)
  whereAt : Option (Fin positions) → ℕ × ℕ

def ids {positions ranks : ℕ} (a : Address positions)
    (p : Option (Fin positions)) (u : Fin ranks) :=
  lookup a.chunks (a.whereAt p).1 ((a.whereAt p).2 + u.val)

def Covers {positions w ranks : ℕ} {geo : TableShape.Geometry}
    (model : TableShape.Model positions w (Fin ranks) geo)
    (height : ℕ) (a : Address positions) :=
  ∀ p r, r.val < height → ∃ chunk k,
    a.chunks[(a.whereAt p).1]? = some chunk ∧
    chunk[(a.whereAt p).2 + (model.rank (model.slot p) r).val]? = some k ∧
    decode k = model.sched (model.slot p) (model.rank (model.slot p) r)

theorem linked {d : Tile} (b : Coordinates d)
    (x : Assignment (geometry b.lo b.hi b.pos) d.positions)
    {height : ℕ} {a : Address d.positions}
    (ok : Covers (DecodedProjection.model d) height a) :
    RankedFactors.Linked b x (ids a) (values (b.lo++b.hi) x b.z a.chunks) height := by
  have aux : ∀ {g h : TableShape.Geometry}
      {l : TableShape.Model d.positions d.width (Fin d.ranks) g}
      {r : TableShape.Model d.positions d.width (Fin d.ranks) h},
      g = h → HEq l r → Covers r height a → Covers l height a := by
    intro g h l r shape same
    subst h
    cases eq_of_heq same
    exact id
  have covered := aux (TableShape.same b.low b.high b.count) b.same ok
  intro p r live
  obtain ⟨_,_,ci,ki,m⟩ := covered p r live
  exact (get (b.lo++b.hi) x b.z ci ki).trans (congrArg (RankedFactors.evalMask _ x b.z) m)

/-- Locate a position in a concatenation without assuming equal chunk sizes. -/
def locate {α : Type} : List (List α) → ℕ → ℕ × ℕ
  | [],_ => (0,0)
  | c::cs,i =>
    if i < c.length then (0,i)
    else let v := locate cs (i-c.length); (v.1+1,v.2)

theorem localize {α : Type} {cs : List (List α)} {i : ℕ} {a : α}
    (mem : cs.flatten[i]? = some a) :
    ∃ c, cs[(locate cs i).1]? = some c ∧ c[(locate cs i).2]? = some a := by
  induction cs generalizing i with
  | nil => simp at mem
  | cons c cs ih =>
    rw [List.flatten_cons] at mem
    rw [locate]
    split
    · next h =>
      rw [List.getElem?_append_left h] at mem
      exact ⟨c,rfl,mem⟩
    · next h =>
      rw [List.getElem?_append_right (le_of_not_gt h)] at mem
      obtain ⟨d,f,g⟩ := ih mem
      exact ⟨d,by simpa only [List.getElem?_cons_succ] using f,g⟩

def expand {α : Type} (f : α → List Key) (c : List α) := (c.map f).flatten

theorem at_offset {α : Type} {f : α → List Key} {c : List α} {i j : ℕ} {a : α}
    (mem : c[i]? = some a) {k : Key} (key : (f a)[j]? = some k) :
    (expand f c)[(expand f (c.take i)).length+j]? = some k := by
  obtain ⟨len,eq⟩ := List.getElem?_eq_some_iff.mp mem
  conv_lhs =>
    arg 1
    unfold expand
    rw [← List.take_append_drop i c,List.map_append,List.flatten_append,
      List.drop_eq_getElem_cons len,eq,List.map_cons,List.flatten_cons]
  unfold expand
  rw [List.getElem?_append_right (Nat.le_add_right _ _)]
  rw [Nat.add_sub_cancel_left,List.getElem?_append_left (List.getElem?_eq_some_iff.mp key).choose,key]

def addresses (f : Reading → List Key) (cs : List (List Reading)) : Address 5114 where
  chunks := cs.map (expand f)
  whereAt p :=
    let v := locate cs (ordinal p)
    (v.1,(expand f ((cs[v.1]?.getD []).take v.2)).length)

theorem address {f : Reading → List Key} {cs : List (List Reading)}
    {p : Option (Fin 5114)} {r : Reading} (mem : cs.flatten[ordinal p]? = some r)
    {j : ℕ} {k : Key} (key : (f r)[j]? = some k) :
    ∃ c, (addresses f cs).chunks[((addresses f cs).whereAt p).1]? = some c ∧
      c[((addresses f cs).whereAt p).2+j]? = some k := by
  obtain ⟨c,hc,hr⟩ := localize mem
  exact ⟨expand f c,by simp [addresses,hc],by simpa only [addresses,hc,Option.getD_some] using
    (at_offset hr key)⟩

def Fits (w m : ℕ) := 1 ≤ w ∧ w ≤ 15 ∧ 0 < m ∧ m < 2^w

/-- The fallback is unreachable for a key used by an accepted position. -/
def code (w m : ℕ) : Key := by
  letI : Decidable (Fits w m) := by unfold Fits; infer_instance
  exact if ok : Fits w m then
    ⟨⟨w-1,by unfold Fits at ok; omega⟩,⟨m-1,by
      have exp : w-1+1 = w := by unfold Fits at ok; omega
      change m-1 < 2^(w-1+1)-1
      rw [exp]
      unfold Fits at ok
      omega⟩⟩ else ⟨0,⟨0,by decide⟩⟩

theorem encoded {w m : ℕ} (ok : Fits w m) :
    width (code w m) = w ∧ (code w m).2.val+1 = m := by
  unfold width code
  rw [dite_eq_left ok]
  unfold Fits at ok
  exact ⟨Nat.sub_add_cancel ok.1,Nat.sub_add_cancel ok.2.2.1⟩

def sequence (s : Source) (r : Reading) :=
  r.packed.groups.toList.map (fun g => code (s.digits+r.digits-1) g.mask)

def Valid (s : Source) (r : Reading) :=
  ∀ i, i < s.rows →
    let u := rankOf s r i
    u.val < 8192 ∧ ∃ g, r.packed.groups[u.val]? = some g ∧
      Fits (s.digits+r.digits-1) g.mask ∧
      g.starts = ((List.range 15).filter (fun j => g.mask.testBit j)).toArray

theorem covers {cs : List (List Reading)} {s : Source}
    (count : cs.flatten.length = 5115) (valid : ∀ r ∈ cs.flatten, Valid s r) :
    Covers (DecodedProjection.model (table s cs.flatten)) s.rows (addresses (sequence s) cs) := by
  intro p row h
  have inside : ordinal p < cs.flatten.length := by rw [count]; exact extent p
  let r := cs.flatten[ordinal p]
  have mem : cs.flatten[ordinal p]? = some r := List.getElem?_eq_getElem inside
  obtain ⟨live,g,member,ok,init⟩ := valid r (List.mem_iff_getElem?.mpr ⟨_,mem⟩) row.val h
  let k := code (s.digits+r.digits-1) g.mask
  have key : (sequence s r)[(rankOf s r row.val).val]? = some k := by
    rw [sequence,List.getElem?_map,Array.getElem?_toList,member]
    rfl
  obtain ⟨chunk,first,next⟩ := address mem key
  have eq : (table s cs.flatten).rank ((table s cs.flatten).slot p) row = rankOf s r row.val := by
    change (cs.flatten[ordinal p]?.map (fun q => rankOf s q row.val)).getD _ = _
    rw [mem]
    rfl
  refine ⟨chunk,k,first,?_,?_⟩
  · change chunk[_ + ((table s cs.flatten).rank ((table s cs.flatten).slot p) row).val]? = some k
    rw [eq]
    exact next
  · change decode k = DecodedProjection.schedule (table s cs.flatten) row p
    refine Eq.trans ?_ (assigned (s := s) mem row).symm
    refine packed live member (encoded ok).1 ?_
    unfold starts k
    rw [(encoded ok).2,init]

theorem receiver {cs : List (List Reading)} {s : Source}
    (b : Coordinates (table s cs.flatten))
    (x : Assignment (geometry b.lo b.hi b.pos) 5114)
    (count : cs.flatten.length = 5115) (valid : ∀ r ∈ cs.flatten, Valid s r) :
    let a := addresses (sequence s) cs
    RankedFactors.Linked b x (ids a) (values (b.lo++b.hi) x b.z a.chunks) s.rows :=
  linked b x (covers count valid)

end
end ScheduleDirectory
