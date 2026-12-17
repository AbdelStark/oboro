import RankedRows

/-! The decoder's mutable rank scan computes the same occurrence
index and per-rank height as the receiver's member lists. -/
namespace RankOffsets
open PackingWire
noncomputable section
set_option maxHeartbeats 550000
set_option maxRecDepth 8192

abbrev State := Array ℕ × Array ℕ × ℕ

def step (rows r : ℕ) (s : State) : Read (ForInStep State) := do
  guard (r < rows)
  return .yield (s.1.modify r (·+1),s.2.1.push (s.1[r]?.getD 0),max s.2.2 (r+1))

structure UpTo (rows : ℕ) (seen : List ℕ) (s : State) : Prop where
  length : s.2.1.size = seen.length
  ceiling : s.2.2 ≤ rows
  range : ∀ r ∈ seen, r < s.2.2
  count : ∀ r, r < rows → s.1[r]? = some (seen.count r)
  index : ∀ i r, seen[i]? = some r → s.2.1[i]? = some ((seen.take i).count r)

variable {rows r : ℕ} {seen : List ℕ} {s u : State} {a b : Cursor}

theorem init (rows : ℕ) :
    UpTo rows [] (Array.replicate rows 0,Array.emptyWithCapacity rows,0) := by
  refine ⟨rfl,Nat.zero_le _,by simp,?_,by simp⟩
  intro i h
  simp [h]

theorem bump (ok : UpTo rows seen s) (h : r < rows) :
    UpTo rows (seen++[r])
      (s.1.modify r (·+1),s.2.1.push (s.1[r]?.getD 0),max s.2.2 (r+1)) := by
  refine ⟨by simp [ok.length],max_le ok.ceiling h,?_,?_,?_⟩
  · intro j mem
    rcases List.mem_append.mp mem with prev|last
    · exact lt_of_lt_of_le (ok.range _ prev) (le_max_left _ _)
    · rw [List.mem_singleton.mp last]
      exact lt_of_lt_of_le (Nat.lt_succ_self r) (le_max_right _ _)
  · intro j live
    simp only [Array.getElem?_modify,ok.count j live,List.count_append,List.count_singleton,
      beq_iff_eq]
    split <;> simp
  · intro i j mem
    simp only [Array.getElem?_push,ok.length]
    by_cases earlier : i < seen.length
    · rw [List.getElem?_append_left earlier] at mem
      rw [ite_eq_right earlier.ne,List.take_append_of_le_length earlier.le,ok.index i j mem]
    have index : i = seen.length := by
      have len := (List.getElem?_eq_some_iff.mp mem).choose
      simp only [List.length_append,List.length_singleton] at len
      omega
    subst i
    rw [List.getElem?_append_right le_rfl, Nat.sub_self] at mem
    have eq : r = j := Option.some.inj mem
    subst j
    simp [ok.count r h]

theorem scan (rest : List ℕ) (ok : UpTo rows seen s)
    (run : (forIn rest s (step rows)).run a = some (u,b)) :
    UpTo rows (seen++rest) u := by
  induction rest generalizing s a seen with
  | nil =>
    rw [List.forIn_nil,StateT.run_pure] at run
    cases run
    simpa
  | cons j rest ih =>
    rw [List.forIn_cons,StateT.run_bind] at run
    obtain ⟨⟨next,c⟩,first,more⟩ := Option.bind_eq_some_iff.mp run
    by_cases valid : j < rows
    · change (step rows j s).run a = some (next,c) at first
      simp [step,guard,valid] at first
      obtain ⟨rfl,rfl⟩ := first
      simpa using ih (bump ok valid) more
    · simp [step,guard,valid] at first

theorem number (p : Position) (i : ℕ) (len : i ≤ p.ranks.size) (j : ℕ) :
    (p.ranks.toList.take i).count j = (RankedRows.members p i j).length := by
  have eq : p.ranks.toList.take i = (List.range i).map (rank p) := by
    refine List.ext_getElem (by simp [Nat.min_eq_left len]) ?_
    intro k _ h
    have bound : k < i := by simpa using h
    rw [List.getElem_take,List.getElem_map,List.getElem_range]
    simp only [rank,Array.getElem?_eq_getElem (bound.trans_le len),Option.getD_some,
      Array.getElem_toList]
  rw [eq,List.count_eq_countP,List.countP_map,List.countP_eq_length_filter]
  rfl

theorem order (p : Position) (size : p.ranks.size = rows)
    (ok : UpTo rows p.ranks.toList s) (eq : p.offsets = s.2.1) :
    RankedRows.Ordered p rows := by
  intro i live
  have inside := live.trans_eq size.symm
  have at_i : p.ranks.toList[i]? = some (rank p i) := by
    simp [rank,Array.getElem?_eq_getElem inside]
  rw [eq,ok.index i _ at_i,number p i inside.le]

variable {α β : Type}

def Returns (m : Read α) (P : α → Prop) :=
  ∀ ⦃s t : Cursor⦄ ⦃x⦄, m.run s = some (x,t) → P x

theorem bind {p : Read α} {k : α → Read β} {P : α → Prop} {Q : β → Prop}
    (first : Returns p P) (next : ∀ i, P i → Returns (k i) Q) : Returns (p >>= k) Q := by
  intro s t x h
  rw [StateT.run_bind] at h
  obtain ⟨⟨y,c⟩,left,right⟩ := Option.bind_eq_some_iff.mp h
  exact next y (first left) right

theorem give (x : α) {P : α → Prop} (out : P x) : Returns (pure x) P := by
  intro s t y run
  rw [StateT.run_pure] at run
  cases run
  exact out

theorem check (p : Prop) [Decidable p] : Returns (guard p) fun _ => p := by
  intro s t x h
  by_contra no
  simp [guard,no] at h

theorem anyResult (m : Read α) : Returns m fun _ => True := by
  intro _ _ _ _
  trivial

def Yields (P : α → Prop) (r : ForInStep α) := ∃ x, r = .yield x ∧ P x

theorem running {P : ℕ → α → Prop} {k : ℕ} {x : α} {f : ℕ → α → Read (ForInStep α)}
    (n : ℕ) (ini : P k x)
    (step : ∀ i a, P i a → Returns (f i a) (Yields (P (i+1)))) :
    Returns (forIn (List.range' k n) x f) (P (k+n)) := by
  induction n generalizing k x with
  | zero =>
    rw [List.range'_zero,List.forIn_nil,Nat.add_zero]
    exact give _ ini
  | succ n ih =>
    rw [List.range'_succ,List.forIn_cons]
    refine bind (step k x ini) ?_
    rintro _ ⟨y,rfl,good⟩
    rw [← Nat.add_assoc, Nat.add_right_comm]
    exact ih good

theorem ranged {P : ℕ → α → Prop} {n : ℕ} {x : α} {f : ℕ → α → Read (ForInStep α)}
    (ini : P 0 x) (step : ∀ i a, P i a → Returns (f i a) (Yields (P (i+1)))) :
    Returns (forIn [:n] x f) (P n) := by
  rw [Std.Legacy.Range.forIn_eq_forIn_range']
  simpa only [Std.Legacy.Range.size,Nat.add_sub_cancel,
    Nat.div_one,Nat.sub_zero,Nat.zero_add] using running (f := f) n ini step

theorem matrix_size (rows width : ℕ) : Returns (matrix rows width)
    fun v => rows ≤ 8192 ∧ v.size = rows*width := by
  let size := fun (_ : ℕ) (m : Array ℕ) => m.size = rows*width
  unfold matrix
  refine bind (check _) fun _ ok => bind (ranged (P := size) (Array.size_replicate) ?_)
    fun y len => give _ ⟨ok.2.1,len⟩
  intro block a len
  refine bind (ranged (P := size) len ?_) fun b good => give _ ⟨b,rfl,good⟩
  intro col b hb
  refine bind (anyResult _) fun v _ => bind (ranged (P := size) hb ?_)
    fun c good => give _ ⟨c,rfl,good⟩
  intro j c hc
  exact give _ ⟨_,rfl,(Array.size_setIfInBounds).trans hc⟩

def initial (rows : ℕ) : State :=
  (Array.replicate rows 0,Array.emptyWithCapacity rows,0)

theorem read_ranks (rows : ℕ) (ranks : Array ℕ) :
    Returns (forIn ranks (initial rows) (step rows)) (UpTo rows ranks.toList) := by
  intro s t x h
  rw [← Array.forIn_toList] at h
  simpa using scan ranks.toList (init rows) h

structure Layout (counts : Array ℕ) (n : ℕ) (groups : Array PackingWire.Group) : Prop where
  length : groups.size = n
  one : ∀ (j : ℕ) (g : PackingWire.Group), groups[j]? = some g →
    (0 < g.mask ∧ g.mask < 2^15 ∧ 0 < counts[j]?.getD 0) ∧
    g.starts = ((List.range 15).filter (fun k => g.mask.testBit k)).toArray ∧
    g.values.size = counts[j]?.getD 0 * g.starts.size

theorem next {counts : Array ℕ} {groups : Array PackingWire.Group} {j m : ℕ}
    (prev : Layout counts j groups) (gate : 0 < m ∧ m < 2^15 ∧ 0 < counts[j]?.getD 0)
    {data : Array ℕ} (size : data.size = counts[j]?.getD 0 *
      ((List.range 15).filter (fun k => m.testBit k)).toArray.size) :
    Layout counts (j+1) (groups.push
      ⟨m,((List.range 15).filter (fun k => m.testBit k)).toArray,data⟩) := by
  refine ⟨by rw [Array.size_push,prev.length],?_⟩
  intro i g h
  rw [Array.getElem?_push,prev.length] at h
  split at h
  · next eq =>
    subst i
    cases h
    exact ⟨gate,rfl,size⟩
  · exact prev.one i g h

def Parsed (rows : ℕ) (p : Position) :=
  rows ≤ 8192 ∧ p.ranks.size = rows ∧ ∃ x : State, UpTo rows p.ranks.toList x ∧
    p.offsets = x.2.1 ∧ Layout x.1 x.2.2 p.groups

theorem parsed (rows : ℕ) : Returns (position rows) (Parsed rows) := by
  unfold position
  refine bind (matrix_size _ _) fun ranks good => bind (read_ranks _ _) fun x ok => ?_
  let P := fun i (a : Array PackingWire.Group × ℕ × ℕ × Std.HashSet ℕ) =>
    Layout x.1 i a.1
  refine bind (ranged (P := P) ⟨rfl,by simp⟩ ?_) fun y hy => give _
    ⟨good.1,by simpa using good.2,x,ok,rfl,hy⟩
  intro j a h
  refine bind (anyResult _) fun m _ => bind (check _) fun _ gate =>
    bind (check _) fun _ _ => bind (check _) fun _ _ =>
    bind (matrix_size _ _) fun data hs => give _ ⟨_,rfl,?_⟩
  exact next h gate hs.2

theorem ordered {p : Position} (ok : Parsed rows p) : RankedRows.Ordered p rows := by
  obtain ⟨_,size,_,state,eq,_⟩ := ok
  exact order p size state eq

theorem column_size {p : Position} (ok : Parsed rows p) {j : ℕ} {g : PackingWire.Group}
    (used : p.groups[j]? = some g) :
    0 < (RankedRows.members p rows j).length ∧
    g.values.size = (RankedRows.members p rows j).length * g.starts.size := by
  obtain ⟨_,size,x,state,_,layout⟩ := ok
  have inside := (Array.getElem?_eq_some_iff.mp used).choose
  rw [layout.length] at inside
  obtain ⟨hit,_,eq⟩ := layout.one j g used
  have counts := number p rows size.ge j
  have le : p.ranks.toList.length ≤ rows := by simp [size]
  rw [List.take_of_length_le le] at counts
  rw [state.count j (inside.trans_le state.ceiling),Option.getD_some,counts] at hit eq
  exact ⟨hit.2.2,eq⟩

open FrozenDecoder (Reading Source rankOf ready)
theorem schedules {s : Source} {r : Reading} (ok : Parsed s.rows r.packed)
    (source : 1 ≤ s.digits ∧ s.digits ≤ 8) (input : ready s r)
    (inGrid : ∀ g ∈ r.packed.groups, g.mask < 2^(s.digits+r.digits-1)) :
    ScheduleDirectory.Valid s r := by
  obtain ⟨bound,len,x,state,_,layout⟩ := ok
  intro i live
  have row : r.packed.ranks.toList[i]? = some (rank r.packed i) := by
    simp [rank,Array.getElem?_eq_getElem (live.trans_eq len.symm)]
  have found := state.range _ (List.mem_iff_getElem?.mpr ⟨_,row⟩)
  have fine := (found.trans_le state.ceiling).trans_le bound
  have id : (rankOf s r i).val = rank r.packed i := by
    simp [rankOf,live,Nat.min_eq_left fine.le]
  have ix : (rankOf s r i).val < r.packed.groups.size := by rw [id,layout.length]; exact found
  have at_rank := Array.getElem?_eq_getElem ix
  obtain ⟨hit,start,_⟩ := layout.one _ _ at_rank
  have limit := inGrid _ (Array.mem_iff_getElem?.mpr ⟨_,at_rank⟩)
  refine ⟨id.symm ▸ fine,_,at_rank,⟨?_,?_,hit.1,limit⟩,start⟩
  · have := input.2.2.1
    omega
  · have := input.2.2.2.1
    omega

def Positions (rows n : ℕ) (ps : Array Position) :=
  ps.size = n ∧ ∀ p ∈ ps, Parsed rows p

private theorem applyRead {p : Read α} {out : α} {P : α → Prop}
    (run : p.run a = some (out,b)) (h : Returns p P) : P out := h run

theorem decoded {wire : ByteArray} {n : ℕ} {ps : Array Position}
    (ok : frame rows n wire = some ps) : Positions rows n ps := by
  unfold frame at ok
  obtain ⟨_,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨ys,u⟩,run,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,_,out⟩ := Option.bind_eq_some_iff.mp ok
  cases out
  apply applyRead run
  refine bind (anyResult _) fun _ _ => bind (check _) fun _ _ =>
    bind (anyResult _) fun _ _ => bind (check _) fun _ _ =>
    bind (anyResult _) fun _ _ => bind (check _) fun _ _ =>
    bind (ranged (P := Positions rows) ⟨rfl,by simp⟩ ?_) (fun x h => give x h)
  intro i a prev
  refine bind (parsed rows) fun p hp => give _ ⟨_,rfl,?_,?_⟩
  · rw [Array.size_push,prev.1]
  intro q mem
  rcases Array.mem_push.mp mem with old|eq
  · exact prev.2 _ old
  · exact eq.symm ▸ hp

private theorem parent {xs : List α} {ys : List β} {R : α → β → Prop}
    (paired : List.Forall₂ R xs ys) {y : β} (mem : y ∈ ys) : ∃ x, R x y := by
  induction paired with
  | nil => contradiction
  | cons h _ ih =>
    rcases List.mem_cons.mp mem with rfl|m
    · exact ⟨_,h⟩
    · exact ih m

open FrozenDecoder (cohort table)

theorem read_all {s : Source} {bs : List JointInputs.Bytes} {cs : List (List Reading)}
    (panels : List.Forall₂ (fun b c => cohort s b = some c) bs cs) :
    ∀ r ∈ cs.flatten, Parsed s.rows r.packed ∧ ready s r := by
  intro r mem
  obtain ⟨c,hc,here⟩ := List.mem_flatten.mp mem
  obtain ⟨b,hb⟩ := parent panels hc
  obtain ⟨valid,_,ps,wire,pair⟩ := FrozenDecoder.panel hb
  refine ⟨?_,valid r here⟩
  obtain ⟨i,p,member,read⟩ := parent pair here
  have shape := (decoded wire).2 p (Array.mem_iff_getElem?.mpr ⟨i,member⟩)
  unfold FrozenDecoder.read at read
  obtain ⟨_,_,eq⟩ := Option.bind_eq_some_iff.mp read
  cases eq
  exact shape

/-- After packet decoding only the enrollment digit bound and the
per-position width guard are needed for validity of the rank directory. -/
theorem directory {s : Source} {bs : List JointInputs.Bytes} {cs : List (List Reading)}
    (panels : List.Forall₂ (fun b c => cohort s b = some c) bs cs)
    (source : 1 ≤ s.digits ∧ s.digits ≤ 8)
    (grid : ∀ r ∈ cs.flatten, ∀ g ∈ r.packed.groups, g.mask < 2^(s.digits+r.digits-1)) :
    (∀ r ∈ cs.flatten, ScheduleDirectory.Valid s r) ∧
    (∀ r ∈ cs.flatten, RankedRows.Ordered r.packed s.rows) := by
  have packed := read_all panels
  exact ⟨fun r h => schedules (packed r h).1 source (packed r h).2 (grid r h),
    fun r h => ordered (packed r h).1⟩

theorem live_cell {p : Position} (ok : Parsed rows p) {i start : ℕ}
    (inside : i < rows) (stored : RankedRows.Stored p (rank p i) start) :
    ∃ (g : PackingWire.Group) (j v : ℕ),
      p.groups[rank p i]? = some g ∧ p.offsets[i]? = some j ∧
      g.values[j*g.starts.size+g.starts.idxOf start]? = some v ∧
      claim p i start = signed v := by
  obtain ⟨g,found,col⟩ := stored
  have offset := ordered ok i inside
  let j := (RankedRows.members p i (rank p i)).length
  have lt : j < (RankedRows.members p rows (rank p i)).length :=
    (List.getElem?_eq_some_iff.mp
      (RankedRows.occurrence (p := p) inside (rfl : rank p i = rank p i))).choose
  have lane := Array.idxOf_lt_size_iff.mpr col
  have safe : j*g.starts.size + g.starts.idxOf start < g.values.size := by
    rw [(column_size ok found).2]
    have atMost := Nat.mul_le_mul_right g.starts.size lt
    rw [Nat.succ_mul] at atMost
    exact (Nat.add_lt_add_left lane _).trans_le atMost
  have read := Array.getElem?_eq_getElem safe
  exact ⟨g,j,_,found,offset,read,active p i start _ _ _ g found offset rfl lane read⟩

theorem mask_test (m w : ℕ) : m >>> w = 0 ↔ m < 2^w := by
  rw [Nat.shiftRight_eq_div_pow]
  simp [Nat.div_eq_zero_iff]

open TableShape (Assignment geometry)
open ScheduleDirectory (addresses sequence ids values)
open CausalEvaluation (Coordinates)

/-- The two premises used by the product check, for arbitrary ordered
regroupings of the decoded panels into workers. -/
theorem factors {s : Source} {bs : List JointInputs.Bytes} {cs chunks : List (List Reading)}
    (panels : List.Forall₂ (fun b c => cohort s b = some c) bs cs)
    (source : 1 ≤ s.digits ∧ s.digits ≤ 8)
    (grid : ∀ r ∈ cs.flatten, ∀ g ∈ r.packed.groups, g.mask >>> (s.digits+r.digits-1) = 0)
    (jobs : cs.flatten = chunks.flatten) (count : chunks.flatten.length = 5115)
    (point : Coordinates (table s chunks.flatten))
    (x : Assignment (geometry point.lo point.hi point.pos) 5114)
    (size : s.rows ≤ 2^(point.lo++point.hi).length)
    {amount : RankedRows.Amounts} {parts : List (List M31Tower.E16)}
    (sums : RankedRows.Supplied point x amount) (outputs : parts.flatten.length = 5115)
    (given : ∀ p, parts.flatten[FrozenDecoder.ordinal p]? =
      some (RankedRows.perPosition point x amount p)) :
    let a := addresses (sequence s) chunks
    (parts.map List.sum).sum = RankedFactors.first point x s.rows ∧
    RankedFactors.Linked point x (ids a) (values (point.lo++point.hi) x point.z a.chunks) s.rows := by
  obtain ⟨valid,order⟩ := directory panels source fun r hr g hg =>
    (mask_test _ _).mp (grid r hr g hg)
  rw [jobs] at valid order
  exact ⟨(RankedRows.regroup point x outputs given).trans
    (RankedRows.batch point x count valid order size (RankedRows.complete point x sums)),
    ScheduleDirectory.receiver point x count valid⟩

end
end RankOffsets
