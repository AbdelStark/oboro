import RankOffsets

/-! Relate the receiver's growing vector of member lists to the
fixed histogram and the offset array in the wire decoder. -/
namespace MemberScan
open PackingWire RankOffsets
noncomputable section
set_option maxHeartbeats 600000
set_option maxRecDepth 8192

abbrev Members := Array (List ℕ)

def add (xs : Members) (i r : ℕ) :=
  (xs ++ Array.replicate (r+1-xs.size) []).modify r (· ++ [i])

def fill : ℕ → Members → List ℕ → Members
  | _, xs, [] => xs
  | i, xs, r::rs => fill (i+1) (add xs i r) rs

def buckets (ranks : Array ℕ) := fill 0 #[] ranks.toList

def lists (p : Position) (height : ℕ) (xs : Members) :=
  ∀ j, xs[j]?.getD [] = RankedRows.members p height j

variable {xs : Members} {r j i rows : ℕ} {p : Position} {s : State} {c : Cursor}

theorem size (xs : Members) (i r : ℕ) : (add xs i r).size = max xs.size (r+1) := by
  simp only [add,Array.size_modify,Array.size_append,Array.size_replicate]
  omega

theorem resize (xs : Members) (r j : ℕ) :
    (xs ++ Array.replicate (r+1-xs.size) [])[j]?.getD [] = xs[j]?.getD [] := by
  rw [Array.getElem?_append,Array.getElem?_replicate]
  split
  · rfl
  · rename_i h
    rw [Array.getElem?_eq_none (Nat.le_of_not_gt h)]
    split <;> rfl

theorem insert (xs : Members) (i r j : ℕ) :
    (add xs i r)[j]?.getD [] =
      if r = j then xs[j]?.getD [] ++ [i] else xs[j]?.getD [] := by
  unfold add
  rw [Array.getElem?_modify]
  split
  · rename_i eq
    subst j
    have live : r < (xs ++ Array.replicate (r+1-xs.size) []).size := by
      rw [Array.size_append,Array.size_replicate]
      omega
    rw [← resize xs r r,Array.getElem?_eq_getElem live]
    rfl
  · exact resize xs r j

theorem extend (ok : lists p i xs) (pos : rank p i = r) :
    lists p (i+1) (add xs i r) := by
  intro j
  rw [insert,ok]
  simp only [RankedRows.members,List.range_succ,List.filter_append,
    List.filter_cons,List.filter_nil,pos,beq_iff_eq]
  split <;> simp

theorem loop (rest : List ℕ) (bounded : ∀ r ∈ rest, r < rows)
    (source : ∀ j r, rest[j]? = some r → rank p (i+j) = r)
    (matched : lists p i xs) (len : s.2.2 = xs.size) :
    ∃ t, (forIn rest s (step rows)).run c = some (t,c) ∧
      t.2.2 = (fill i xs rest).size ∧ lists p (i+rest.length) (fill i xs rest) := by
  induction rest generalizing i xs s with
  | nil => exact ⟨s,by rw [List.forIn_nil,StateT.run_pure]; rfl,len,matched⟩
  | cons r rs ih =>
    have live := bounded r (List.mem_cons_self ..)
    have here : rank p i = r := source 0 r rfl
    have later : ∀ j k, rs[j]? = some k → rank p (i+1+j) = k := by
      intro j k hit
      rw [show i+1+j = i+(j+1) by omega]
      exact source (j+1) k hit
    let u : State := (s.1.modify r (·+1),s.2.1.push (s.1[r]?.getD 0),max s.2.2 (r+1))
    have same : u.2.2 = (add xs i r).size := by rw [size,← len]
    obtain ⟨t,run,finish,good⟩ :=
      ih (fun j hj => bounded j (List.mem_cons_of_mem _ hj)) later (extend matched here) same
    have head : (step rows r s).run c = some (.yield u,c) := by
      simp [step,guard,live,u]
    refine ⟨t,?_,finish,?_⟩
    · rw [List.forIn_cons,StateT.run_bind,head]
      exact run
    · rw [List.length_cons,show i+(rs.length+1) = i+1+rs.length by omega]
      exact good

theorem decoded (p : Position) (bounded : ∀ r ∈ p.ranks.toList, r < rows) (c : Cursor) :
    ∃ t, (forIn p.ranks (initial rows) (step rows)).run c = some (t,c) ∧
      UpTo rows p.ranks.toList t ∧ t.2.2 = (buckets p.ranks).size ∧
      lists p p.ranks.size (buckets p.ranks) := by
  have source : ∀ j r, p.ranks.toList[j]? = some r → rank p (0+j) = r := by
    intro j k hit
    simp [rank,← Array.getElem?_toList,hit]
  obtain ⟨t,run,len,ls⟩ := loop (xs := #[]) (s := initial rows) (c := c) _
    bounded source (by intro j; simp [RankedRows.members]) rfl
  rw [Array.forIn_toList] at run
  exact ⟨t,run,read_ranks _ _ run,len,by simpa [buckets] using ls⟩

theorem heights (state : UpTo rows p.ranks.toList s)
    (len : s.2.2 = xs.size) (ok : lists p p.ranks.size xs) {members : List ℕ}
    (hit : xs[j]? = some members) :
    s.1[j]? = some members.length := by
  have inside := (Array.getElem?_eq_some_iff.mp hit).choose
  have low : j < rows := inside.trans_le (len ▸ state.ceiling)
  have assoc := ok j
  rw [hit,Option.getD_some] at assoc
  have h := number p p.ranks.size le_rfl j
  rw [← assoc,← Array.length_toList,List.take_length] at h
  rw [state.count j low,h]

theorem locate (state : UpTo rows p.ranks.toList s) (size_eq : p.ranks.size = rows)
    (matches_rows : lists p rows xs) (offsets : p.offsets = s.2.1)
    (live : i < rows) :
    ∃ k, p.offsets[i]? = some k ∧ (xs[rank p i]?.getD [])[k]? = some i := by
  have at_i := order p size_eq state offsets i live
  refine ⟨_,at_i,?_⟩
  rw [matches_rows]
  exact RankedRows.occurrence live rfl

end
end MemberScan
