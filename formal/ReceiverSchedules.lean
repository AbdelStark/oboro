import RankStores

/-! Resolve a live output through its stored rank, the worker's
rewritten ID and the final two-field entry, in that order. -/
namespace ReceiverSchedules
open ReceiverPanel ReceiverPosition ReceiverDirectory GroupVisits
open FrozenDecoder (Reading Source rankOf ordinal mask)
open ScheduleDirectory (addresses sequence code decode)
open ScheduleTable (fields Fields Table)
open ScheduleRemap (collect fetch)
noncomputable section
set_option maxHeartbeats 690000
set_option maxRecDepth 8192

variable {s : Source} {z : Reading} {r : Record}

def inputs (s : Source) (z : Reading) : List Fields :=
  z.packed.groups.toList.map fun g => (s.digits+z.digits-1,UInt16.ofNat g.mask)

theorem callbacks (ok : Agrees s r z) :
    inputs s z = r.visits.map (fun v => (s.digits+z.digits-1,UInt16.ofNat v.mask)) := by
  simp [inputs,ok.ok.groups,group]

theorem keys (source : 1 ≤ s.digits ∧ s.digits ≤ 8) (valid : FrozenDecoder.ready s z)
    (parsed : RankOffsets.Parsed s.rows z.packed)
    (fits : ∀ g ∈ z.packed.groups, g.mask >>> (s.digits+z.digits-1) = 0) :
    inputs s z = (sequence s z).map fields := by
  unfold inputs ScheduleDirectory.sequence
  rw [List.map_map]
  apply List.map_congr_left
  intro g h
  have inside : g ∈ z.packed.groups := by simpa using h
  obtain ⟨i,hi⟩ := Array.mem_iff_getElem?.mp inside
  obtain ⟨_,_,_,_,_,layout⟩ := parsed
  have positive := (layout.one i g hi).1.1
  have low := valid.2.2.1
  have high := valid.2.2.2.1
  exact (ScheduleTable.raw ⟨by omega,by omega,positive,
    (RankOffsets.mask_test _ _).mp (fits g inside)⟩).symm

variable {a : CanonicalPanels.Anchor} {db : JointInputs.History}
  {reqs : List JointInputs.Request} {bs : List JointInputs.Bytes}
  {rs : List Record} {cs chunks : List (List Reading)}

def workers (s : Source) (chunks : List (List Reading)) :=
  chunks.map (fun c => (c.map (inputs s)).flatten)

theorem batches (proof : Session s a db reqs bs rs cs) (source : 1 ≤ s.digits ∧ s.digits ≤ 8)
    (jobs : cs.flatten = chunks.flatten) :
    workers s chunks = (addresses (sequence s) chunks).chunks.map (List.map fields) := by
  change _ = (chunks.map (ScheduleDirectory.expand (sequence s))).map (List.map fields)
  unfold workers
  rw [List.map_map]
  apply List.map_congr_left
  intro c hc
  change _ = (ScheduleDirectory.expand (sequence s) c).map fields
  rw [ScheduleDirectory.expand,List.map_flatten,List.map_map]
  refine congrArg List.flatten (List.map_congr_left ?_)
  intro p hp
  have mem : p ∈ cs.flatten := by rw [jobs]; exact List.mem_flatten.mpr ⟨c,hc,hp⟩
  have parsed := RankOffsets.read_all proof.read p mem
  exact keys source parsed.2 parsed.1 (ReceiverDirectory.extent proof.paired p mem)

/-- The remapped ID vector is indexed in the order of the worker's
callback visits. A missing row, ID or entry propagates to the result. -/
def load (s : Source) (r : Record) (t : Table) (out : List (List UInt16))
    (loc : ℕ × ℕ) (i : ℕ) : Option Fields := do
  let rank ← (RankStores.ranks s.rows r)[i]?.map UInt16.toNat
  let id ← fetch out loc.1 (loc.2+rank)
  t.entries[id]?

def schedule (entry : Fields) := decode (code entry.1 entry.2.toNat)

theorem loadAll (proof : Session s a db reqs bs rs cs) (source : 1 ≤ s.digits ∧ s.digits ≤ 8)
    (jobs : cs.flatten = chunks.flatten) :
    ∃ t out, collect ScheduleTable.empty (workers s chunks) = some (t,out) ∧
      ScheduleTable.Valid (ScheduleDirectory.directory (addresses (sequence s) chunks).chunks) t ∧
      ∀ p z, chunks.flatten[ordinal p]? = some z → ∀ i, i < s.rows →
        ∃ entry, load s (atPosition rs p) t out ((addresses (sequence s) chunks).whereAt p) i =
          some entry ∧ schedule entry = mask s z (rankOf s z i) := by
  obtain ⟨t,out,built,valid,_,look⟩ :=
    ScheduleRemap.built (addresses (sequence s) chunks).chunks
  refine ⟨t,out,by rw [batches proof source jobs,built],valid,?_⟩
  intro p item hit i live
  have found := hit
  rw [← jobs] at found
  have agree := indexed proof.paired found
  have parsed := (RankOffsets.read_all proof.read item (List.mem_iff_getElem?.mpr ⟨_,found⟩)).1
  have store := RankStores.restored agree.ok parsed live
  have good := RankOffsets.schedules parsed source agree.ready (fun g h =>
    (RankOffsets.mask_test _ _).mp (agree.fits g h))
  obtain ⟨small,g,atGroup,fits,marks⟩ := good i live
  let k := code (s.digits+item.digits-1) g.mask
  have key : (sequence s item)[(rankOf s item i).val]? = some k := by
    rw [ScheduleDirectory.sequence,List.getElem?_map,Array.getElem?_toList,atGroup]
    rfl
  obtain ⟨_,worker,value⟩ := ScheduleDirectory.address hit key
  obtain ⟨id,entry⟩ := look _ _ worker _ _ value
  refine ⟨fields k,?_,?_⟩
  · simp only [load,store.1,Option.bind_eq_bind,Option.bind_some,id,entry]
  · have eq := ScheduleDirectory.encoded fits
    have old : code (fields k).1 (fields k).2.toNat = k := by
      change code (ScheduleDirectory.width k) (fields k).2.toNat = k
      rw [ScheduleTable.read,eq.1,eq.2]
    rw [schedule,old]
    refine ScheduleDirectory.packed small atGroup eq.1 ?_
    unfold ScheduleDirectory.starts k
    rw [eq.2,marks]

end
end ReceiverSchedules
