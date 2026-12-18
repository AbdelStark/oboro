import RankLimbs

/-! The local mask dot at the end of the indexed opening. -/
namespace ReceiverTerminal
open ReceiverDirectory ReceiverPosition ReceiverSchedules
open FrozenDecoder (Reading Source table ordinal rankOf mask)
open ScheduleDirectory (addresses sequence)
open M31Tower (E16)
open GroupedPoint (position alpha)
open CircleGenerator (eqRow)
open CausalEvaluation (Coordinates)
open TableShape (Assignment geometry)
open ScheduleTable (Table)
open RankStores (ranks)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192

abbrev Pos := Option (Fin 5114)
abbrev Maps := List (List UInt16)

variable {s : Source} {a : CanonicalPanels.Anchor} {db : JointInputs.History}
  {reqs : List JointInputs.Request} {bs : List JointInputs.Bytes}
  {rs : List Record} {cs chunks : List (List Reading)} {ys : List Reading}

def Aligned {g : TableShape.Geometry}
    (m : TableShape.Model 5114 s.width (Fin 8193) g) (ys : List Reading) :=
  ∀ (p : Pos) z, ys[ordinal p]? = some z → ∀ i,
    m.rank (m.slot p) i = rankOf s z i.val ∧
    m.sched (m.slot p) (m.rank (m.slot p) i) = mask s z (rankOf s z i.val)

theorem aligned (b : Coordinates (table s ys)) : Aligned (s := s) b.data ys := by
  have aux : ∀ {g h : TableShape.Geometry}
      {l : TableShape.Model 5114 s.width (Fin 8193) g}
      {r : TableShape.Model 5114 s.width (Fin 8193) h},
      g = h → HEq l r → Aligned (s := s) r ys → Aligned (s := s) l ys := by
    intro g h l r shape same
    subst h
    cases eq_of_heq same
    exact id
  refine aux (TableShape.same b.low b.high b.count) b.same ?_
  intro p z hit i
  refine ⟨?_,FrozenDecoder.assigned hit i⟩
  change (ys[ordinal p]?.map (fun q => rankOf s q i.val)).getD 8192 = _
  rw [hit]
  rfl

theorem length (n : ℕ) (r : Record) : (ranks n r).size = n := by
  have all : ∀ (vs : List GroupVisits.Visit) (j : ℕ) (ar : Array UInt16),
      (RankStores.assign ar j vs).size = ar.size := by
    intro vs
    induction vs with
    | nil => exact fun _ _ => rfl
    | cons h t ih =>
      intro j ar
      rw [RankStores.assign,ih,RankStores.size]
  rw [ranks,all,Array.size_replicate]

def find (t : Table) (out : Maps) (loc : ℕ × ℕ) (u : ℕ) : Option ScheduleTable.Fields := do
  let id ← ScheduleRemap.fetch out loc.1 (loc.2+u)
  t.entries[id]?

theorem read {r : Record} {z : Reading} {t : Table} {out : Maps} {loc : ℕ × ℕ}
    (same : ReceiverPanel.Agrees s r z) (parsed : RankOffsets.Parsed s.rows z.packed)
    {i : ℕ} (live : i < s.rows) :
    (RankLimbs.atRow (ranks s.rows r) i).toNat = (rankOf s z i).val ∧
    (rankOf s z i).val < r.visits.length ∧
    load s r t out loc i = find t out loc (rankOf s z i).val := by
  obtain ⟨eq,bound⟩ := RankStores.restored same.ok parsed live
  refine ⟨?_,bound,?_⟩
  · have h : i < (ranks s.rows r).size := by rw [length]; exact live
    rw [Array.getElem?_eq_getElem h,Option.map_some,Option.some.injEq] at eq
    rw [RankLimbs.atRow,Array.getElem?_eq_getElem h,Option.getD_some,eq]
  · simp only [load,eq,Option.bind_eq_bind,Option.bind_some,find]

variable (b : Coordinates (table s chunks.flatten))
    (x : Assignment (geometry b.lo b.hi b.pos) 5114) (t : Table) (out : Maps)

def multiplier (p : Pos) (u : ℕ) :=
  let loc := (addresses (sequence s) chunks).whereAt p
  ((find t out loc u).map fun entry =>
    ScheduleDirectory.dot (b.lo++b.hi) x b.z (schedule entry)).getD 0

section
variable {K P : Type} [Field K] [Fintype P] (rows pos : List K)
  (z : GroupedPoint.Challenges rows.length P → K)
  (slot : Option P ↪ RowBindings.Index pos.length)

def weight (i : RowBindings.Index rows.length) := eqRow rows i.val * alpha z i

def byPosition (terms : Option P → K) :=
  ∑ p, eqRow pos (slot p).val * position z p * terms p

theorem assemble {k : ℕ} (rank : RowBindings.Index pos.length → RowBindings.Index rows.length → Fin k)
    (m : Option P → ℕ → K) (terms : Option P → K) (h : ℕ)
    (agree : ∀ p, terms p = ∑ u : Fin k, m p u.val * ∑ i, if rank (slot p) i = u then
      (if i.val < h then weight rows z i else 0) else 0) :
    byPosition rows pos z slot terms = RankedFactors.compactTerminal rows pos z slot rank
      Prod.mk (fun v => m v.1 v.2.val) h := by
  unfold byPosition RankedFactors.compactTerminal
  exact Finset.sum_congr rfl fun p _ => congrArg (eqRow pos (slot p).val * position z p * ·)
    (agree p)
end

def factor (rs : List Record) :=
  byPosition (b.lo++b.hi) b.pos x b.data.slot fun p =>
    RankLimbs.dot (ranks s.rows (atPosition rs p)) (atPosition rs p).visits.length
      (RankedRows.full (weight (b.lo++b.hi) x)) (multiplier b x t out p)

variable (proof : Session s a db reqs bs rs cs) (source : 1 ≤ s.digits ∧ s.digits ≤ 8)
  (jobs : cs.flatten = chunks.flatten)
  (built : ScheduleRemap.collect ScheduleTable.empty (workers s chunks) = some (t,out))

include proof source jobs built in
theorem resolve (p : Pos) :
    let r := atPosition rs p
    let ar := ranks s.rows r
    s.rows ≤ 8192 ∧
    (∀ i, i < s.rows → (RankLimbs.atRow ar i).toNat < r.visits.length) ∧
    ∀ i, i.val < s.rows →
      (RankLimbs.atRow ar i.val).toNat = (b.data.rank (b.data.slot p) i).val ∧
      multiplier b x t out p (b.data.rank (b.data.slot p) i).val =
        RankedFactors.evalMask (b.lo++b.hi) x b.z
          (b.data.sched (b.data.slot p) (b.data.rank (b.data.slot p) i)) := by
  obtain ⟨t',out',ok,_,loads⟩ := loadAll proof source jobs
  rw [built,Option.some.injEq,Prod.mk.injEq] at ok
  obtain ⟨rfl,rfl⟩ := ok
  have inside : ordinal p < chunks.flatten.length := by
    rw [← jobs,proof.count]
    exact FrozenDecoder.extent p
  let z := chunks.flatten[ordinal p]
  have hit : chunks.flatten[ordinal p]? = some z := List.getElem?_eq_getElem inside
  have seen := hit
  rw [← jobs] at seen
  have same := indexed proof.paired seen
  have parsed := (RankOffsets.read_all proof.read z (List.mem_iff_getElem?.mpr ⟨_,seen⟩)).1
  let loc := (addresses (sequence s) chunks).whereAt p
  have good := fun {i} (h : i < s.rows) => read (t := t) (out := out) (loc := loc) same parsed h
  refine ⟨parsed.1,fun i h => (good h).1.trans_lt (good h).2.1,?_⟩
  intro i h
  obtain ⟨col,_,entry⟩ := good h
  obtain ⟨a,loaded,maskEq⟩ := loads p z hit i.val h
  rw [entry] at loaded
  obtain ⟨rk,key⟩ := aligned b p z hit i
  refine ⟨col.trans (congrArg Fin.val rk.symm),?_⟩
  erw [key,rk,multiplier]
  change ((find t out loc (rankOf s z i.val).val).map _).getD _ = _
  rw [loaded,Option.map_some,Option.getD_some,maskEq]
  exact ScheduleDirectory.reversed_dot _ x b.z _

def values (pair : Pos × Fin 8193) := multiplier b x t out pair.1 pair.2.val

theorem position_sum {n h k : ℕ} (r : Record) (m : ℕ → E16)
    (w : RowBindings.Index n → E16) (rk : RowBindings.Index n → Fin k)
    (room : h ≤ 2^n) (cap : h ≤ 8192)
    (valid : ∀ i, i < h → (RankLimbs.atRow (ranks h r) i).toNat < r.visits.length)
    (eq : ∀ i, i.val < h → (RankLimbs.atRow (ranks h r) i.val).toNat = (rk i).val) :
    RankLimbs.dot (ranks h r) r.visits.length (RankedRows.full w) m =
      ∑ u : Fin k, m u.val * ∑ i : RowBindings.Index n, if rk i = u then (if i.val < h then w i else 0) else 0 := by
  have done := RankLimbs.padded (ranks h r) r.visits.length w m
    (fun i => m (rk i).val) (by rw [length]; exact cap) (by rw [length]; exact room)
    (by rw [length]; exact valid) (by rw [length]; exact fun i hi => congrArg m (eq i hi))
  rw [length] at done
  rw [IndexedSteps.mask_dot rk (fun i => if i.val < h then w i else 0) (fun u => m u.val)]
  with_reducible_and_instances exact done

include proof source jobs built in
theorem final_factor (room : s.rows ≤ 2^(b.lo++b.hi).length) :
    factor b x t out rs = RankedFactors.last b x Prod.mk (values b x t out) s.rows := by
  have live := resolve b x t out proof source jobs built
  unfold factor RankedFactors.last values
  refine assemble (b.lo++b.hi) b.pos x b.data.slot b.data.rank (multiplier b x t out) _ s.rows ?_
  intro p
  have step := position_sum (atPosition rs p) (multiplier b x t out p)
    (weight (b.lo++b.hi) x) (b.data.rank (b.data.slot p)) room (live p).1
    (live p).2.1 (fun i h => ((live p).2.2 i h).1)
  dsimp only [table] at step ⊢
  with_reducible_and_instances exact step

include proof source jobs built in
theorem checked (room : s.rows ≤ 2^(b.lo++b.hi).length) {v total : E16}
    (valid : OpeningReplay.Accepted total (factor b x t out rs) v) :
    OpeningReplay.Accepted total (b.factor x b.z) v := by
  have count := proof.count
  rw [jobs] at count
  have live := resolve b x t out proof source jobs built
  have link : RankedFactors.Linked b x Prod.mk (values b x t out) s.rows :=
    fun p i h => ((live p).2.2 i h).2
  refine RankedFactors.terminal_check b x Prod.mk (values b x t out)
    (RankedFactors.frozen s _ count) link ?_
  exact (congrArg (fun z => OpeningReplay.Accepted total z v)
    (final_factor b x t out proof source jobs built room)).mp valid

end
end ReceiverTerminal
