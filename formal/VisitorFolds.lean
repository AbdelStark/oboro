import ReceiverFrame

/-! The row-major slice in the ranked receiver fixes each list of
weighted signed values used in the public middle coefficient. -/
namespace VisitorFolds
open PackingWire MemberScan GroupVisits ReceiverPosition RankedRows
open M31Tower (E16)
open FrozenDecoder (Reading Source ordinal table)
open TableShape (Assignment geometry)
open CausalEvaluation (Coordinates)
noncomputable section
set_option maxHeartbeats 650000
set_option maxRecDepth 8192

def entries (v : Visit) (col : ℕ) (weight : ℕ → E16) : List SignedRows.Entry :=
  List.ofFn fun i : Fin v.members.length =>
    (weight (v.members.get i),v.data[i.val*(marks v.mask).length+col]?.getD 0)

def Active (r : Record) (u start : ℕ) :=
  ∃ (v : Visit) (col : ℕ), r.visits[u]? = some v ∧ (marks v.mask)[col]? = some start

variable {rows u start col : ℕ} {r : Record} {p : Position} {v : Visit}

theorem active (ok : Matches rows r p) :
    Active r u start ↔ Stored p u start := by
  constructor
  · rintro ⟨visit,col,hit,used⟩
    exact ⟨_,(ReceiverPosition.visit ok hit).1,List.mem_toArray.mpr
      (List.mem_iff_getElem?.mpr ⟨col,used⟩)⟩
  rintro ⟨g,found,stored⟩
  rw [ok.groups,List.getElem?_toArray,List.getElem?_map] at found
  obtain ⟨v,hit,eq⟩ := Option.map_eq_some_iff.mp found
  subst g
  obtain ⟨idx,used⟩ := List.mem_iff_getElem?.mp (List.mem_toArray.mp stored)
  exact ⟨v,idx,hit,used⟩

theorem gathered (ok : Matches rows r p) (hit : r.visits[u]? = some v)
    (used : (marks v.mask)[col]? = some start) (weights : ℕ → E16) :
    entries v col weights = gather p rows u start weights := by
  obtain ⟨live,eq⟩ := List.getElem?_eq_some_iff.mp used
  rw [gather_eq ok.offsets,← (ReceiverPosition.visit ok hit).2]
  unfold entries
  refine List.ext_getElem (by simp) ?_
  intro i h hi
  have bound : i < v.members.length := by simpa using hi
  have apply := cell ok hit (List.getElem?_eq_getElem bound) live
  rw [eq] at apply
  rw [List.getElem_ofFn,List.getElem_map]
  simp only [List.get_eq_getElem,apply,Option.getD_some]

open SignedRows (Entry reduce chunk)

def blocks (n : ℕ) : ℕ → List Entry → List (List Entry)
  | 0, _ => []
  | _+1, [] => []
  | k+1, x::xs => (x::xs).take n :: blocks n k ((x::xs).drop n)

theorem partition {n fuel : ℕ} (more : 0 < n) (xs : List Entry) (room : xs.length ≤ fuel) :
    (blocks n fuel xs).flatten = xs ∧ ∀ b ∈ blocks n fuel xs, b.length ≤ n := by
  induction fuel generalizing xs with
  | zero =>
    have empty := List.length_eq_zero_iff.mp (by omega : xs.length = 0)
    simp [empty,blocks]
  | succ k ih =>
    cases xs with
    | nil => simp [blocks]
    | cons x xs =>
      obtain ⟨eq,bounded⟩ := ih ((x::xs).drop n) (by rw [List.length_drop]; omega)
      rw [blocks,List.flatten_cons,eq,List.take_append_drop]
      exact ⟨rfl,fun b hb => (List.mem_cons.mp hb).elim
        (fun h => h ▸ (by simp : ((x::xs).take n).length ≤ n)) (bounded b)⟩

def largest (v : Visit) := v.data.toList.toFinset.sup Int.natAbs

theorem limit (v : Visit) (col : ℕ) (weight : ℕ → E16) :
    ∀ x ∈ entries v col weight, x.2.natAbs ≤ largest v := by
  intro x mem
  obtain ⟨i,rfl⟩ := List.mem_ofFn.mp mem
  let k := i.val*(marks v.mask).length+col
  change (v.data[k]?.getD 0).natAbs ≤ largest v
  cases h : v.data[k]? with
  | none => exact Nat.zero_le _
  | some z =>
    have belongs : z ∈ v.data.toList := List.mem_iff_getElem?.mpr
      ⟨k,by rw [Array.getElem?_toList,h]⟩
    exact Finset.le_sup (f := Int.natAbs) (List.mem_toFinset.mpr belongs)

def bounded (v : Visit) := ∀ n ∈ v.data, n.natAbs ≤ 2^31

theorem largest_bound (ok : bounded v) : largest v ≤ 2^31 := by
  exact Finset.sup_le fun n h => ok n (by simpa using h)

def fold (v : Visit) (col : ℕ) (weight : ℕ → E16) :=
  if largest v = 0 then (0 : E16)
  else
    let size := v.members.length
    let groups := blocks (chunk (largest v) size) size (entries v col weight)
    (groups.map reduce).sum

theorem folded (v : Visit) (fit : bounded v) (live : 0 < v.members.length) (col : ℕ)
    (weight : ℕ → E16) : Folds (entries v col weight) (fold v col weight) := by
  unfold fold
  split
  · rename_i h
    exact .zero (by rw [← h]; exact limit v col weight)
  rename_i h
  have capacity := (SignedRows.chunk_live _ _ (Nat.pos_of_ne_zero h) (largest_bound fit) live).2
  obtain ⟨eq,ok⟩ := partition (fuel := v.members.length) capacity
    (entries v col weight) (by simp [entries])
  refine .blocked _ _ _ eq ?_ ok
  intro b mem t inside
  apply limit v col weight t
  rw [← eq]
  exact List.mem_flatten.mpr ⟨b,mem,inside⟩

/-- Assign the folded value to each visited start, leaving every
unvisited rank or start at zero. -/
def value (r : Record) (u start : ℕ) (weight : ℕ → E16) : E16 := Id.run do
  let some v := r.visits[u]? | return 0
  let col := (marks v.mask).idxOf start
  if col ≥ (marks v.mask).length then return 0
  return fold v col weight

theorem output (hit : r.visits[u]? = some v) (used : (marks v.mask)[col]? = some start)
    (weight : ℕ → E16) : value r u start weight = fold v col weight := by
  obtain ⟨live,eq⟩ := List.getElem?_eq_some_iff.mp used
  have unique : (marks v.mask).Nodup := List.nodup_range.filter _
  rw [← eq]
  simp [value,hit,unique.idxOf_getElem col live,not_le_of_gt live]

theorem unused (miss : ¬Active r u start) (weights : ℕ → E16) :
    value r u start weights = 0 := by
  cases h : r.visits[u]? with
  | none => simp [value,h]
  | some v =>
    have missing : start ∉ marks v.mask := fun mem =>
      let ⟨idx,entry⟩ := List.mem_iff_getElem?.mp mem
      miss ⟨v,idx,h,entry⟩
    simp [value,h,List.idxOf_eq_length_iff.mpr missing]

theorem machine (a : Array Int32) (stored : v.data = a.map Int32.toInt) : bounded v := by
  intro n mem
  rw [stored,Array.mem_map] at mem
  obtain ⟨x,_,rfl⟩ := mem
  have := x.le_toInt
  have := x.toInt_lt
  omega

def Native (r : Record) := ∀ v ∈ r.visits, ∃ a : Array Int32, v.data = a.map Int32.toInt

theorem computed (ok : Matches rows r p) (parsed : RankOffsets.Parsed rows p)
    (native : Native r) (u start : ℕ) (weight : ℕ → E16) :
    (Stored p u start → Folds (gather p rows u start weight) (value r u start weight)) ∧
    (¬Stored p u start → value r u start weight = 0) := by
  rw [← active ok]
  refine ⟨?_,fun missing => unused missing weight⟩
  rintro ⟨v,col,hit,used⟩
  obtain ⟨a,stored⟩ := native v (List.mem_iff_getElem?.mpr ⟨_,hit⟩)
  obtain ⟨indexed,eq⟩ := ReceiverPosition.visit ok hit
  have nonempty : 0 < v.members.length := by
    rw [eq]
    exact (RankOffsets.column_size parsed indexed).1
  rw [← gathered ok hit used,output hit used]
  exact folded v (machine a stored) nonempty col weight

open GroupedPoint (alpha offset)

variable {s : Source} {rs : List Reading}
    (b : Coordinates (table s rs)) (x : Assignment (geometry b.lo b.hi b.pos) 5114)

def amounts (records : Option (Fin 5114) → Record) : Amounts :=
  fun i j g => value (records i) j.val (offset g) (full (alpha x))

theorem supplied {records : Option (Fin 5114) → Record}
    (checked : ∀ i r, rs[ordinal i]? = some r →
      Matches s.rows (records i) r.packed ∧ Native (records i) ∧ RankOffsets.Parsed s.rows r.packed) :
    Supplied b x (amounts b x records) := by
  intro i r hit j g
  obtain ⟨ok,native,parsed⟩ := checked i r hit
  exact computed ok parsed native _ _ _

end
end VisitorFolds
