import ScheduleRemap

/-! Indexed writes to Position.ranks, in callback order. -/
namespace RankStores
open ReceiverPosition ReceiverPanel GroupVisits PackingWire
open ScheduleTable (narrow)
open FrozenDecoder (Reading Source rankOf)
noncomputable section
set_option maxHeartbeats 600000
set_option maxRecDepth 8192

def write (a : Array UInt16) (j : ℕ) (members : List ℕ) :=
  members.foldl (fun b i => b.setIfInBounds i (UInt16.ofNat j)) a

variable {i j rows : ℕ} {a : Array UInt16} {p : Position} {r : Record}

theorem size (a : Array UInt16) (j : ℕ) (members : List ℕ) :
    (write a j members).size = a.size := by
  induction members generalizing a with
  | nil => rfl
  | cons n rest ih =>
    exact (ih _).trans Array.size_setIfInBounds

theorem update (live : i < a.size) (j : ℕ) (members : List ℕ) :
    (write a j members)[i]? =
      if i ∈ members then some (UInt16.ofNat j) else a[i]? := by
  induction members generalizing a with
  | nil => simp [write]
  | cons n rest ih =>
    change (write (a.setIfInBounds n (UInt16.ofNat j)) j rest)[i]? = _
    rw [ih (by simpa using live),Array.getElem?_setIfInBounds]
    by_cases h : i ∈ rest
    · simp [h]
    by_cases eq : n = i
    · simp [eq,live]
    · simp [eq,h,Ne.symm eq]

def assign (a : Array UInt16) (first : ℕ) : List Visit → Array UInt16
  | [] => a
  | v::rest => assign (write a first v.members) (first+1) rest

def Ordered (p : Position) (height first : ℕ) (vs : List Visit) :=
  ∀ k v, vs[k]? = some v → v.members = RankedRows.members p height (first+k)

theorem stored (vs : List Visit) (aligned : Ordered p rows j vs)
    (len : a.size = rows) (live : i < rows) :
    (assign a j vs)[i]? =
      if j ≤ rank p i ∧ rank p i < j+vs.length
      then some (UInt16.ofNat (rank p i)) else a[i]? := by
  induction vs generalizing j a with
  | nil => simp [assign,show ¬ (j ≤ rank p i ∧ rank p i < j) by omega]
  | cons v rest ih =>
    have step : Ordered p rows (j+1) rest := by
      intro k u h
      rw [aligned (k+1) u h,show j+(k+1) = j+1+k by omega]
    rw [assign,ih step ((size _ _ _).trans len),update (live.trans_eq len.symm),
      aligned 0 v rfl,Nat.add_zero, List.length_cons]
    simp only [RankedRows.member,live,true_and]
    by_cases eq : rank p i = j
    · simp [eq]
    · split_ifs <;> first | rfl | omega

theorem aligned (same : Matches rows r p) : Ordered p rows 0 r.visits := by
  intro k v h
  have found := same.lists k
  rw [(same.consumed k v h).1,Option.getD_some] at found
  rw [Nat.zero_add]
  exact found

theorem bounded (same : Matches rows r p) (parsed : RankOffsets.Parsed rows p) :
    r.visits.length ≤ rows ∧ ∀ k v, r.visits[k]? = some v →
      k < 65536 ∧ v.members.Nodup ∧ ∀ o ∈ v.members, o < rows := by
  obtain ⟨maxRows,_,_,state,_,layout⟩ := parsed
  have length := layout.length
  rw [same.groups,List.size_toArray,List.length_map] at length
  refine ⟨length.le.trans state.ceiling,?_⟩
  intro k v h
  have small := (List.getElem?_eq_some_iff.mp h).choose
  rw [aligned same _ _ h]
  exact ⟨small.trans_le (length.le.trans (state.ceiling.trans
    (maxRows.trans (by decide)))),RankedRows.unique _ _ _,fun _ mem => (RankedRows.member.mp mem).1⟩

def ranks (rows : ℕ) (r : Record) := assign (Array.replicate rows 0) 0 r.visits

theorem restored {s : Source} {z : Reading}
    (same : Matches s.rows r z.packed) (parsed : RankOffsets.Parsed s.rows z.packed)
    (live : i < s.rows) :
    (ranks s.rows r)[i]?.map UInt16.toNat = some (rankOf s z i).val ∧
      (rankOf s z i).val < r.visits.length := by
  obtain ⟨bound,len,_,state,_,layout⟩ := parsed
  have row : z.packed.ranks.toList[i]? = some (rank z.packed i) := by
    simp [rank,Array.getElem?_eq_getElem (live.trans_eq len.symm)]
  have found := state.range _ (List.mem_iff_getElem?.mpr ⟨_,row⟩)
  have length := layout.length
  rw [same.groups,List.size_toArray,List.length_map] at length
  have fit := (found.trans_le state.ceiling).trans_le bound
  have idEq : (rankOf s z i).val = rank z.packed i := by
    simp [rankOf,live,Nat.min_eq_left fit.le]
  rw [idEq,length,ranks,stored r.visits (aligned same) Array.size_replicate live]
  simp [length,found,narrow (fit.trans (by decide))]

end
end RankStores
