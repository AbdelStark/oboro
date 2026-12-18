import GroupVisits

/-! Indexed positions from rank loads to the exact signed entries
of each call to the receiver's visitor. -/
namespace ReceiverPosition
open PackingWire MemberScan GroupVisits
noncomputable section
set_option maxHeartbeats 730000
set_option maxRecDepth 8192

structure Record where
  ranks : Array ℤ
  visits : List Visit

def codes (r : Record) := r.ranks.map zigzag

structure ReadAt (rows : ℕ) (s t : Cursor) (r : Record) : Prop where
  shape : 0 < rows ∧ rows ≤ 8192
  body : ∃ (u : Cursor) (w : ℕ), w ≤ 15 ∧ unpack rows 1 s u r.ranks ∧
    (∀ k ∈ (codes r).toList, k < rows) ∧
    Visits (buckets (codes r)) w 0 none [] u r.visits t

structure Matches (rows : ℕ) (r : Record) (p : Position) : Prop where
  ranks : p.ranks = codes r
  offsets : RankedRows.Ordered p rows
  lists : MemberScan.lists p rows (buckets (codes r))
  groups : p.groups = (r.visits.map group).toArray
  consumed : ∀ (j : ℕ) (v : Visit), r.visits[j]? = some v →
    (buckets (codes r))[j]? = some v.members ∧ v.data.size = v.members.length * (marks v.mask).length

variable {rows i j k w : ℕ} {s u t : Cursor} {r : Record} {p : Position} {v : Visit}
    {xs : Members} {prev : Previous} {seen : List ℕ} {vs : List Visit}

theorem visited (tr : Visits xs w i prev seen s vs t) (small : w ≤ 15)
    (bounds : ∀ (j : ℕ) (ms : List ℕ), xs[j]? = some ms → ms.length ≤ 8192)
    (found : vs[k]? = some v) :
    xs[i+k]? = some v.members ∧ v.data.size = v.members.length * (marks v.mask).length := by
  induction tr generalizing k with
  | stop => simp at found
  | @more i prev seen s u t head rest hit live _ nz extent _ _ read _ ih =>
    cases k with
    | zero =>
      have eq : head = v := Option.some.inj found
      subst head
      have fits := ((RankOffsets.mask_test _ _).mp extent).trans_le
        (Nat.pow_le_pow_right (by decide : 0 < 2) small)
      have dim := (BlockMatrix.accepted
        ⟨live,bounds i _ hit,width nz fits⟩ read).2
      exact ⟨hit,by rw [count fits] at dim; exact dim⟩
    | succ k =>
      rw [show i+k.succ = i+1+k by omega]
      exact ih found

theorem histogram {x : RankOffsets.State} (size : p.ranks.size = rows)
    (ok : RankOffsets.UpTo rows p.ranks.toList x) (len : x.2.2 = xs.size)
    (ls : MemberScan.lists p p.ranks.size xs) : refer xs rows x.1 := by
  intro j ms hit
  refine ⟨heights ok len ls hit,?_⟩
  have eq := ls j
  rw [hit,Option.getD_some] at eq
  rw [eq,RankedRows.members]
  exact (List.length_filter_le _ _).trans (by rw [List.length_range,size])

theorem accepted (tr : ReadAt rows s t r) :
    ∃ p, (position rows).run s = some (p,t) ∧ Matches rows r p := by
  obtain ⟨shape,u,w,small,data,bound,rest⟩ := tr
  obtain ⟨first,dim⟩ := BlockMatrix.accepted
    ⟨shape.1,shape.2,by decide,by decide⟩ data
  have size : (codes r).size = rows := by simp [codes,dim]
  let empty : Position := ⟨codes r,#[],#[]⟩
  obtain ⟨x,loop,ok,len,ls⟩ := MemberScan.decoded empty bound u
  have limits := histogram (p := empty) size ok len ls
  obtain ⟨out,run,groups⟩ := GroupVisits.read shape.2 small limits rest
  let result : Position := ⟨codes r,x.2.1,out.1⟩
  refine ⟨result,?_,rfl,RankOffsets.order result size ok rfl,?_,groups,?_⟩
  · change (matrix rows 1).run s = some (codes r,u) at first
    change (forIn (codes r) (RankOffsets.initial rows) (RankOffsets.step rows)).run u =
      some (x,u) at loop
    rw [← len] at run
    unfold RankOffsets.initial RankOffsets.step at loop
    unfold GroupVisits.step marks at run
    simp only [position,StateT.run_bind,first,Option.bind_eq_bind,Option.bind,loop,run]
    rfl
  · rw [← size]
    exact ls
  · intro j v hit
    have result := visited rest small (fun k ms h => ((limits k ms h).2).trans shape.2) hit
    rwa [Nat.zero_add] at result

theorem visit (ok : Matches rows r p) (hit : r.visits[j]? = some v) :
    p.groups[j]? = some (group v) ∧ v.members = RankedRows.members p rows j := by
  have assoc := ok.lists j
  rw [(ok.consumed _ _ hit).1,Option.getD_some] at assoc
  exact ⟨by rw [ok.groups,List.getElem?_toArray,List.getElem?_map,hit]; rfl,assoc⟩

theorem cell (ok : Matches rows r p) (hit : r.visits[j]? = some v)
    (row : v.members[k]? = some i) (col : w < (marks v.mask).length) :
    v.data[k*(marks v.mask).length+w]? = some (claim p i (marks v.mask)[w]) := by
  obtain ⟨placed,ordered⟩ := visit ok hit
  have index := (List.getElem?_eq_some_iff.mp row).choose
  have bound : k*(marks v.mask).length+w < v.data.size := by
    rw [(ok.consumed j v hit).2]
    have room := Nat.mul_le_mul_right (marks v.mask).length index
    rw [Nat.succ_mul] at room
    omega
  have unique : (marks v.mask).Nodup := List.nodup_range.filter _
  have address := unique.idxOf_getElem w col
  rw [ordered] at row
  rw [← RankedRows.read_column ok.offsets row,Array.getElem?_eq_getElem bound]
  simp [RankedRows.column,placed,group,List.idxOf_toArray,address,not_le_of_gt col,
    Array.getElem?_eq_getElem bound,round_trip]

theorem absent (ok : Matches rows r p) (hit : r.visits[j]? = some v)
    (row : v.members[k]? = some i) (missing : w ∉ marks v.mask) : claim p i w = 0 := by
  obtain ⟨placed,ordered⟩ := visit ok hit
  rw [ordered] at row
  rw [← RankedRows.read_column ok.offsets row]
  simp [RankedRows.column,placed,group,List.idxOf_eq_length_iff.mpr missing]

theorem coverage (parsed : RankOffsets.Parsed rows p) (ok : Matches rows r p)
    (live : i < rows) :
    ∃ v k, r.visits[rank p i]? = some v ∧ p.offsets[i]? = some k ∧ v.members[k]? = some i := by
  obtain ⟨_,size,_,state,_,layout⟩ := parsed
  have row : p.ranks.toList[i]? = some (rank p i) := by
    simp [rank,Array.getElem?_eq_getElem (live.trans_eq size.symm)]
  have found := state.range _ (List.mem_iff_getElem?.mpr ⟨_,row⟩)
  rw [← layout.length,ok.groups,List.size_toArray,List.length_map] at found
  have hit := List.getElem?_eq_getElem found
  refine ⟨_,_,hit,ok.offsets i live,?_⟩
  rw [(visit ok hit).2]
  exact RankedRows.occurrence live rfl

theorem unique (ok : Matches rows r p) (hit : r.visits[j]? = some v)
    (found : v.members[k]? = some i) : j = rank p i ∧ p.offsets[i]? = some k := by
  rw [(visit ok hit).2] at found
  obtain ⟨live,belongs⟩ := RankedRows.member.mp (List.mem_iff_getElem?.mpr ⟨k,found⟩)
  subst j
  obtain ⟨h,eq⟩ := List.getElem?_eq_some_iff.mp found
  obtain ⟨h',eq'⟩ := List.getElem?_eq_some_iff.mp (RankedRows.occurrence live (rfl : rank p i = _))
  have same := (RankedRows.unique p rows (rank p i)).getElem_inj_iff.mp (eq.trans eq'.symm)
  exact ⟨rfl,same.symm ▸ ok.offsets i live⟩

end
end ReceiverPosition
