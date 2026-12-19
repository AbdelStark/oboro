import ReceiverTerminal

/-! The terminal verifier may omit rank zero from the integer scatters
and obtain its weight by subtraction from the sum of live rows. -/
namespace FirstRank
open M31Tower (E16)
open RankWords (Entry scatter)
open RankLimbs (entries atRow)
open Finset
noncomputable section
set_option maxHeartbeats 650000
set_option maxRecDepth 8192

def keep (e : Entry) := e.1.toNat != 0

/-- Deleting rank-zero updates leaves every other slot unchanged. -/
theorem skip (xs : List Entry) {u : ℕ} (other : u ≠ 0)
    (a b : Array UInt64) (start : a[u]? = b[u]?) :
    ((xs.filter keep).foldl RankWords.add a)[u]? = (xs.foldl RankWords.add b)[u]? := by
  induction xs generalizing a b with
  | nil => exact start
  | cons e xs ih =>
    rw [List.filter_cons,List.foldl_cons]
    split
    · rw [List.foldl_cons]
      apply ih
      simp only [RankWords.add,Array.getElem?_modify,start]
    · next no =>
      have first : e.1.toNat = 0 := by simpa [keep] using no
      apply ih
      simp [RankWords.add,Array.getElem?_modify,start,first,Ne.symm other]

def later (a : Array UInt16) (w : ℕ → E16) (k u : ℕ) :=
  FieldDraw.join fun j =>
    let z := ((scatter k ((entries a w j).filter keep))[u]?).getD 0
    (MersenneWords.new64 z.toNat : M31Tower.F)

theorem same (a : Array UInt16) (w : ℕ → E16) (k u : ℕ) (nz : u ≠ 0) :
    later a w k u = RankLimbs.value a w k u := by
  unfold later RankLimbs.value RankLimbs.wide scatter
  apply congrArg FieldDraw.join
  funext j
  rw [skip _ nz _ (Array.replicate k 0) rfl]

theorem bounded (a : Array UInt16) (w : ℕ → E16) (j : Fin 16)
    {k u : ℕ} (cap : a.size ≤ 8192) (slot : u < k) :
    ∃ z, (scatter k ((entries a w j).filter keep))[u]? = some z ∧ z.toNat < 2^44 := by
  have canon : RankWords.canonical ((entries a w j).filter keep) := by
    intro e mem
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp (List.mem_filter.mp mem).1
    rw [RankLimbs.word]
    exact ZMod.val_lt _
  have bound : ((entries a w j).filter keep).length ≤ 8192 :=
    (List.length_filter_le _ _).trans (by simpa [entries] using cap)
  obtain ⟨z,hit,_,fit⟩ := RankWords.total canon bound slot
  exact ⟨z,hit,fit⟩

def step (v m : ℕ → E16) (state : E16 × E16) (u : ℕ) :=
  (state.1 + m u * v u, state.2 - v u)

theorem reduce (v m : ℕ → E16) (us : List ℕ) (start : E16 × E16) :
    us.foldl (step v m) start =
      (start.1 + (us.map (fun u => m u * v u)).sum, start.2 - (us.map v).sum) := by
  induction us generalizing start with
  | nil => simp
  | cons a xs ih =>
    rw [List.foldl_cons,ih]
    simp only [step,List.map_cons,List.sum_cons,add_assoc,sub_sub]

def dot (a : Array UInt16) (k : ℕ) (w m : ℕ → E16) (live : E16) :=
  let ids := (List.range k).filter (· != 0)
  let result := ids.foldl (step (later a w k) m) (0,live)
  result.1 + m 0 * result.2

theorem remaining (k : ℕ) (f : ℕ → E16) :
    (((List.range k).filter (· != 0)).map f).sum =
      ∑ u ∈ (range k).erase 0, f u := by
  rw [← List.sum_toFinset f (List.nodup_range.filter _),List.toFinset_filter,List.toFinset_range]
  apply sum_congr _ (fun _ _ => rfl)
  ext u
  simp [and_comm]

theorem reconstruct (a : Array UInt16) (w m : ℕ → E16) {k : ℕ}
    (cap : a.size ≤ 8192) (pos : 0 < k)
    (valid : ∀ i, i < a.size → (atRow a i).toNat < k) :
    dot a k w m (∑ i ∈ range a.size, w i) = RankLimbs.dot a k w m := by
  let v := RankLimbs.value a w k
  have total : ∑ u ∈ range k, v u = ∑ i ∈ range a.size, w i := by
    simpa only [RankLimbs.dot,one_mul,v] using RankLimbs.distribute a k w (fun _ => 1) cap valid
  have eq : ∀ u ∈ (range k).erase 0, later a w k u = v u :=
    fun u hu => same a w k u (mem_erase.mp hu).1
  have recover : (∑ i ∈ range a.size, w i) - (∑ u ∈ (range k).erase 0, v u) = v 0 := by
    rw [← total,← add_sum_erase (range k) v (mem_range.mpr pos),add_sub_cancel_right]
  simp only [dot,reduce,zero_add,remaining]
  rw [sum_congr rfl eq,recover,sum_congr rfl
    (show ∀ u ∈ (range k).erase 0, m u * later a w k u = m u * v u from
      fun u hu => congrArg (m u * ·) (eq u hu))]
  exact sum_erase_add (range k) (fun u => m u * v u) (mem_range.mpr pos)

open ReceiverDirectory ReceiverPosition ReceiverSchedules
open ReceiverTerminal (Maps multiplier weight byPosition)
open FrozenDecoder (Reading Source table)
open CausalEvaluation (Coordinates)
open TableShape (Assignment geometry)
open ScheduleTable (Table)
open RankStores (ranks)

variable {s : Source} {a : CanonicalPanels.Anchor} {db : JointInputs.History}
  {reqs : List JointInputs.Request} {bs : List JointInputs.Bytes}
  {rs : List Record} {cs chunks : List (List Reading)}
  (b : Coordinates (table s chunks.flatten))
  (x : Assignment (geometry b.lo b.hi b.pos) 5114) (t : Table) (out : Maps)

def factor (rs : List Record) :=
  let w := RankedRows.full (weight (b.lo++b.hi) x)
  let live := ∑ i ∈ range s.rows, w i
  byPosition (b.lo++b.hi) b.pos x b.data.slot fun p =>
    dot (ranks s.rows (atPosition rs p)) (atPosition rs p).visits.length
      w (multiplier b x t out p) live

theorem terminal (proof : Session s a db reqs bs rs cs) (height : 0 < s.rows)
    (source : 1 ≤ s.digits ∧ s.digits ≤ 8) (jobs : cs.flatten = chunks.flatten)
    (built : ScheduleRemap.collect ScheduleTable.empty (workers s chunks) = some (t,out)) :
    factor b x t out rs = ReceiverTerminal.factor b x t out rs := by
  unfold factor ReceiverTerminal.factor
  apply congrArg (byPosition (b.lo++b.hi) b.pos x b.data.slot)
  funext p
  have ok := ReceiverTerminal.resolve b x t out proof source jobs built p
  have h := reconstruct (ranks s.rows (atPosition rs p))
    (RankedRows.full (weight (b.lo++b.hi) x)) (multiplier b x t out p)
    (by rw [ReceiverTerminal.length]; exact ok.1)
    (lt_of_le_of_lt (Nat.zero_le _) (ok.2.1 0 height))
    (by rw [ReceiverTerminal.length]; exact ok.2.1)
  rw [ReceiverTerminal.length] at h
  exact h

theorem checked (proof : Session s a db reqs bs rs cs) (height : 0 < s.rows)
    (source : 1 ≤ s.digits ∧ s.digits ≤ 8) (jobs : cs.flatten = chunks.flatten)
    (built : ScheduleRemap.collect ScheduleTable.empty (workers s chunks) = some (t,out))
    (room : s.rows ≤ 2^(b.lo++b.hi).length) {v total : E16}
    (valid : OpeningReplay.Accepted total (factor b x t out rs) v) :
    OpeningReplay.Accepted total (b.factor x b.z) v := by
  rw [terminal b x t out proof height source jobs built] at valid
  exact ReceiverTerminal.checked b x t out proof source jobs built room valid

end
end FirstRank
