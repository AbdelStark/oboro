import ReceiverDirectory
import MaskIterator

/-! The receiver's per-position update walks starts in increasing
order, folds every rank and adds at those starts only. -/
namespace VisitorMiddle
open ReceiverPanel ReceiverPosition GroupVisits VisitorFolds
open FrozenDecoder (Reading Source ordinal table)
open TableShape (Assignment geometry)
open CausalEvaluation (Coordinates)
open GroupedPoint (Start alpha offset gamma)
open M31Tower (E16)
open ReceiverDirectory (atPosition)
noncomputable section
set_option maxHeartbeats 770000
set_option maxRecDepth 8192

abbrev Sums := ℕ → E16

def scatter (v : Visit) (weight : Sums) : List ℕ → ℕ → Sums → Sums
  | [], _, sums => sums
  | start::rest, j, sums =>
    scatter v weight rest (j+1) fun k =>
      if k = start then sums k + fold v j weight else sums k

variable {v : Visit} {r : Record} {u w : ℕ}

theorem update (keys : List ℕ) (order : keys.Nodup) (j : ℕ)
    (sums weight : Sums) (i : ℕ) :
    scatter v weight keys j sums i =
      sums i + if i ∈ keys then fold v (j+keys.idxOf i) weight else 0 := by
  induction keys generalizing j sums with
  | nil => simp [scatter]
  | cons a rest ih =>
    obtain ⟨fresh,unique⟩ := List.nodup_cons.mp order
    rw [scatter,ih unique]
    by_cases eq : i = a
    · subst i
      simp [fresh]
    · simp [eq,Ne.symm eq,show j + 1 + rest.idxOf i = j + (rest.idxOf i + 1) by omega]

def addRank (weight : Sums) (sums : Sums) (v : Visit) :=
  scatter v weight (marks v.mask) 0 sums

def contribution (weight : Sums) (i : ℕ) (v : Visit) :=
  if i ∈ marks v.mask then fold v ((marks v.mask).idxOf i) weight else 0

theorem iterator (within : v.mask < 2^w) (small : w ≤ 15) (weight sums : Sums)
    {sp : List (ℕ × ℕ)} (ok : MaskIterator.ranges w 16 (MaskIterator.initial v.mask w) = some sp) :
    scatter v weight (sp.map Prod.fst) 0 sums = addRank weight sums v := by
  rw [(MaskIterator.keys within small ok).1]
  rfl

theorem combined (visits : List Visit) (sums weight : Sums) (i : ℕ) :
    visits.foldl (addRank weight) sums i =
      sums i + (visits.map (contribution weight i)).sum := by
  induction visits generalizing sums with
  | nil => simp
  | cons head more ih =>
    have nodup : (marks head.mask).Nodup := List.nodup_range.filter _
    rw [List.foldl_cons,ih,addRank,update _ nodup]
    simp [contribution,add_assoc]

theorem atRank (hit : r.visits[u]? = some v) (weight : Sums) (i : ℕ) :
    contribution weight i v = value r u i weight := by
  by_cases mem : i ∈ marks v.mask
  · have live := List.idxOf_lt_length_iff.mpr mem
    simp [contribution,value,hit,mem,not_le_of_gt live]
  simp [contribution,value,hit,mem]

theorem padded (bound : r.visits.length ≤ 8193) (weight : Sums) (i : ℕ) :
    (r.visits.map (contribution weight i)).sum =
      ∑ u : Fin 8193, value r u.val i weight := by
  let f := fun j => value r j i weight
  have rule : (r.visits.map (contribution weight i)).sum =
      ∑ j ∈ Finset.range r.visits.length, f j := by
    rw [← Fin.sum_univ_eq_sum_range]
    conv_lhs => rw [← List.ofFn_get r.visits,List.map_ofFn,List.sum_ofFn]
    refine Finset.sum_congr rfl fun j _ => ?_
    exact atRank (r := r) (List.getElem?_eq_getElem j.isLt) weight i
  rw [rule]
  change _ = ∑ j : Fin 8193, f j.val
  rw [Fin.sum_univ_eq_sum_range]
  refine Finset.sum_subset (Finset.range_mono bound) ?_
  intro j _ outside
  have miss := List.getElem?_eq_none (Nat.le_of_not_gt (mt Finset.mem_range.mpr outside))
  simp [f,value,miss]

def weighted (r : Record) (weight : Sums) := r.visits.foldl (addRank weight) (fun _ => 0)

theorem sum (bound : r.visits.length ≤ 8193) (weight : Sums) (i : ℕ) :
    weighted r weight i = ∑ u : Fin 8193, value r u.val i weight := by
  rw [weighted,combined,zero_add,padded bound]

theorem heights {h : ℕ} {p : PackingWire.Position} (ok : Matches h r p) (parsed : RankOffsets.Parsed h p) :
    r.visits.length ≤ 8193 := by
  obtain ⟨bound,_,_,state,_,layout⟩ := parsed
  have eq := layout.length
  rw [ok.groups,List.size_toArray,List.length_map] at eq
  exact eq.le.trans ((state.ceiling.trans bound).trans (by decide))

theorem all_starts (fn : Start → E16) (weight : Sums) (bound : r.visits.length ≤ 8193) :
    (∑ k : Fin 15, fn (finSuccEquiv 14 k) * weighted r weight k.val) =
      ∑ g : Start, fn g * ∑ u : Fin 8193, value r u.val (offset g) weight := by
  refine Fintype.sum_equiv (finSuccEquiv 14) _ _ fun k => ?_
  have idx : offset (finSuccEquiv 14 k) = k.val := by
    refine Fin.cases ?_ (fun j => ?_) k <;> rfl
  rw [idx,sum bound]

variable {src : Source} {zs : List Reading}
    (point : Coordinates (table src zs))
    (x : Assignment (geometry point.lo point.hi point.pos) 5114)

def dot (i : Option (Fin 5114)) (rec : Record) :=
  GroupedPoint.position x i * ∑ k : Fin 15,
    gamma x (finSuccEquiv 14 k) * weighted rec (RankedRows.full (alpha x)) k.val

theorem inner (i : Option (Fin 5114)) (records : Option (Fin 5114) → Record)
    (bound : (records i).visits.length ≤ 8193) :
    dot point x i (records i) =
      RankedRows.perPosition point x (amounts point x records) i := by
  unfold dot
  unfold RankedRows.perPosition RankedRows.mixAt
  simp only [all_starts (gamma x) _ bound,amounts]

open ReceiverDirectory (Session)
open ScheduleDirectory (addresses sequence ids values)
open JointInputs (Request History Bytes)
open CanonicalPanels (Anchor)

variable {a : Anchor} {db : History} {reqs : List Request} {bs : List Bytes}
    {cs chunks : List (List Reading)} {rs : List Record}

theorem size (proof : Session src a db reqs bs rs cs) (i : Option (Fin 5114)) :
    (atPosition rs i).visits.length ≤ 8193 := by
  have bound := (FrozenDecoder.extent i).trans_eq proof.count.symm
  have hit := List.getElem?_eq_getElem bound
  have aligned := ReceiverDirectory.indexed proof.paired hit
  exact heights aligned.ok
    (RankOffsets.read_all proof.read _ (List.mem_iff_getElem?.mpr ⟨_,hit⟩)).1

def rowDots (rs : List Record) :=
  List.ofFn fun i : Fin 5115 =>
    let p := finSuccEquiv 5114 i
    dot point x p (atPosition rs p)

theorem position (proof : Session src a db reqs bs rs cs) (i : Option (Fin 5114)) :
    (rowDots point x rs)[ordinal i]? =
      some (RankedRows.perPosition point x (amounts point x (atPosition rs)) i) := by
  let k := (finSuccEquiv 5114).symm i
  have eq : k.val = ordinal i := by cases i <;> rfl
  have idx : k.val < (rowDots point x rs).length := by rw [rowDots,List.length_ofFn]; exact k.isLt
  unfold rowDots at idx ⊢
  rw [← eq,List.getElem?_eq_getElem idx,List.getElem_ofFn]
  change some (dot point x (finSuccEquiv 5114 k) (atPosition rs (finSuccEquiv 5114 k))) = _
  rw [show finSuccEquiv 5114 k = i from Equiv.apply_symm_apply _ _,inner point x i _ (size proof i)]

theorem products (proof : Session src a db reqs bs rs cs) (source : 1 ≤ src.digits ∧ src.digits ≤ 8)
    (jobs : cs.flatten = chunks.flatten)
    (b : Coordinates (table src chunks.flatten))
    (y : Assignment (geometry b.lo b.hi b.pos) 5114)
    (cover : src.rows ≤ 2^(b.lo++b.hi).length)
    {parts : List (List E16)} {q : PointGrammar.Words}
    (ordered : parts.flatten = rowDots b y rs)
    (checked : q 14 = (parts.map List.sum).sum) :
    let d := addresses (sequence src) chunks
    q 14 = RankedFactors.first b y src.rows ∧
    RankedFactors.Linked b y (ids d) (values (b.lo++b.hi) y b.z d.chunks) src.rows := by
  refine ReceiverDirectory.products proof source jobs b y cover ?_ ?_ checked
  · rw [ordered,rowDots,List.length_ofFn]
  · intro i
    rw [ordered]
    exact position b y proof i

end
end VisitorMiddle
