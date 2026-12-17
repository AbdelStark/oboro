import ScheduleDirectory
import SignedRows

/-! Gathering signed columns in original row order and reducing the
per-rank contributions into the public middle coefficient. -/
namespace RankedRows
open FrozenDecoder GroupedPoint
open M31Tower (E16)
open RowBindings (Index)
open CausalEvaluation (Coordinates)
open DecodedProjection (Tile)
open TableShape (Assignment geometry)
noncomputable section
set_option maxHeartbeats 600000
set_option maxRecDepth 8192

open PackingWire (Position rank claim signed)

def members (p : Position) (height u : ℕ) :=
  (List.range height).filter (fun i => rank p i == u)

theorem member {p : Position} {height u i : ℕ} :
    i ∈ members p height u ↔ i < height ∧ rank p i = u := by
  simp [members]

theorem unique (p : Position) (height u : ℕ) :
    (members p height u).Nodup := List.nodup_range.filter _

/-- The append offset is the number of earlier rows at this rank. -/
theorem occurrence {p : Position} {height u i : ℕ}
    (live : i < height) (belongs : rank p i = u) :
    (members p height u)[(members p i u).length]? = some i := by
  have split : members p height u = members p i u ++
      i :: ((List.range height).drop (i+1)).filter (fun j => rank p j == u) := by
    have at_i : i < (List.range height).length := by simpa
    conv_lhs =>
      unfold members
      rw [← List.take_append_drop i (List.range height),List.filter_append,
        List.drop_eq_getElem_cons at_i,List.getElem_range,List.take_range,min_eq_left live.le]
    simp [members,belongs]
  rw [split,List.getElem?_append_right le_rfl,Nat.sub_self]
  rfl

def column (p : Position) (u j start : ℕ) : ℤ := Id.run do
  let some g := p.groups[u]? | return 0
  let col := g.starts.idxOf start
  if col ≥ g.starts.size then return 0
  return signed (g.values[j*g.starts.size+col]?.getD 0)

def Ordered (p : Position) (height : ℕ) :=
  ∀ i, i < height → p.offsets[i]? = some (members p i (rank p i)).length

theorem read_column {p : Position} {height u : ℕ} (ok : Ordered p height)
    {i j : ℕ} (row : (members p height u)[j]? = some i) (start : ℕ) :
    column p u j start = claim p i start := by
  obtain ⟨len,eq⟩ := List.getElem?_eq_some_iff.mp row
  have mem := List.mem_iff_getElem?.mpr ⟨j,row⟩
  obtain ⟨live,belongs⟩ := member.mp mem
  obtain ⟨len',eq'⟩ := List.getElem?_eq_some_iff.mp (occurrence live belongs)
  have same := (unique p height u).getElem_inj_iff.mp (eq.trans eq'.symm)
  subst u
  rw [same]
  cases seen : p.groups[rank p i]? <;> simp [column,claim,ok i live,seen]

open SignedRows (Entry result reduce chunk)

def gather (p : Position) (height u start : ℕ) (weight : ℕ → E16) : List Entry :=
  let rows := members p height u
  List.ofFn fun j : Fin rows.length => (weight (rows.get j),column p u j.val start)

theorem gather_eq {p : Position} {height : ℕ}
    (ok : Ordered p height) (u start : ℕ) (w : ℕ → E16) :
    gather p height u start w =
      (members p height u).map (fun i => (w i,claim p i start)) := by
  conv_rhs =>
    arg 2
    rw [← List.ofFn_get (members p height u)]
  rw [List.map_ofFn]
  refine congrArg List.ofFn (funext fun j => ?_)
  exact Prod.ext rfl (read_column ok (List.getElem?_eq_getElem j.isLt) start)

/-- A zero column may bypass all chunks. Otherwise each chunk must fit
the same bound that the signed accumulator uses across the rank. -/
inductive Folds (xs : List Entry) : E16 → Prop where
  | zero (empty : ∀ t ∈ xs, t.2.natAbs ≤ 0) : Folds xs 0
  | blocked (blocks : List (List Entry)) (m n : ℕ) (groups : blocks.flatten = xs)
      (maximal : ∀ a ∈ blocks, ∀ t ∈ a, t.2.natAbs ≤ m)
      (cap : ∀ a ∈ blocks, a.length ≤ chunk m n) : Folds xs (blocks.map reduce).sum

theorem correct {xs : List Entry} {v : E16} (fold : Folds xs v) : v = result xs := by
  cases fold with
  | zero empty => exact (SignedRows.zero xs empty).symm
  | blocked parts m n groups maximal cap =>
    exact (SignedRows.folded parts m n maximal cap).trans (congrArg result groups)

theorem sum_rank {p : Position} {height : ℕ}
    (ok : Ordered p height) (u start : ℕ) (w : ℕ → E16)
    {v : E16} (fold : Folds (gather p height u start w) v) :
    v = ∑ i ∈ (members p height u).toFinset, w i * (claim p i start : E16) := by
  rw [correct fold,gather_eq ok,result,List.map_map,List.sum_toFinset _ (unique p height u)]
  rfl

def full {n : ℕ} (w : Index n → E16) (i : ℕ) := w (Fin.ofNat (2^n) i)

theorem padded {p : Position} {height n : ℕ}
    (ok : Ordered p height) (size : height ≤ 2^n) (u start : ℕ) (w : Index n → E16)
    {v : E16} (fold : Folds (gather p height u start (full w)) v) :
    v = ∑ i : Index n, if i.val < height ∧ rank p i.val = u then
      w i * (claim p i.val start : E16) else 0 := by
  let f := fun i => full w i * (claim p i start : E16)
  have cut : (members p height u).toFinset =
      (Finset.range (2^n)).filter (fun i => i < height ∧ rank p i = u) := by
    ext i
    simp only [List.mem_toFinset,member,Finset.mem_filter,Finset.mem_range]
    exact ⟨fun h => ⟨h.1.trans_le size,h⟩,And.right⟩
  rw [sum_rank ok u start (full w) fold,cut,Finset.sum_filter]
  rw [← Fin.sum_univ_eq_sum_range
    (fun i => if i < height ∧ rank p i = u then f i else 0) (2^n)]
  apply Finset.sum_congr rfl
  intro i _
  have eq : Fin.ofNat (2^n) i.val = i := Fin.ext ((Fin.val_ofNat _ _).trans (Nat.mod_eq_of_lt i.isLt))
  simp only [f,full,eq]

def capture {positions width ranks : ℕ} {geo : TableShape.Geometry}
    (model : TableShape.Model positions width (Fin ranks) geo)
    (s : Source) (rows : List Reading) (atRow : Option (Fin positions) → ℕ) :=
  ∀ p, ∃ r, rows[atRow p]? = some r ∧
    ∀ i, i.val < s.rows →
      (model.rank (model.slot p) i).val = rank r.packed i.val ∧
      ∀ g, model.reported (i,p,g) = (claim r.packed i.val (offset g) : E16)

theorem inputs {s : Source} {rows : List Reading} (len : rows.length = 5115)
    (valid : ∀ r ∈ rows, ScheduleDirectory.Valid s r) :
    capture (DecodedProjection.model (table s rows)) s rows ordinal := by
  intro p
  have inside : ordinal p < rows.length := by rw [len]; exact extent p
  let r := rows[ordinal p]
  have mem : rows[ordinal p]? = some r := List.getElem?_eq_getElem inside
  refine ⟨r,mem,fun i live => ⟨?_,fun g => ?_⟩⟩
  · have use := (valid r (List.mem_iff_getElem?.mpr ⟨_,mem⟩) i.val live).1
    change ((rows[ordinal p]?.map (fun q => rankOf s q i.val)).getD 8192).val = _
    rw [mem,Option.map_some,Option.getD_some]
    simp only [rankOf,ite_eq_left live] at use ⊢
    omega
  · change (DecodedProjection.claims (table s rows) i p g : E16) = _
    exact congrArg (Int.cast : ℤ → E16) (reported mem i live g)

abbrev Amounts := Option (Fin 5114) → Fin 8193 → Start → E16

variable {rows : List Reading} {s : Source} (b : Coordinates (table s rows))
    (x : Assignment (geometry b.lo b.hi b.pos) 5114)

theorem received (len : rows.length = 5115)
    (valid : ∀ r ∈ rows, ScheduleDirectory.Valid s r) : capture b.data s rows ordinal := by
  have aux : ∀ {g h : TableShape.Geometry}
      {l : TableShape.Model 5114 s.width (Fin 8193) g}
      {r : TableShape.Model 5114 s.width (Fin 8193) h},
      g = h → HEq l r → capture r s rows ordinal → capture l s rows ordinal := by
    intro g h l r shape same
    subst h
    cases eq_of_heq same
    exact id
  exact aux (TableShape.same b.low b.high b.count) b.same (inputs len valid)

def Accumulated (amount : Amounts) :=
  ∀ p r, rows[ordinal p]? = some r →
    ∀ (u : Fin 8193) (g : Start), Folds
      (gather r.packed s.rows u.val (offset g) (full (alpha x))) (amount p u g)

def mixAt {K P R : Type} [Field K] [Fintype R] {n : ℕ}
    (xp : Challenges n P → K) (amount : Option P → R → Start → K) (p : Option P) :=
  position xp p * ∑ g, gamma xp g * ∑ u, amount p u g

theorem mix_eq {K P R : Type} [Field K] [Fintype P] [Fintype R] [DecidableEq R]
    {n : ℕ} (xp : Challenges n P → K) (amount : Option P → R → Start → K)
    (report : Cells n P → K) (rk : Option P → Index n → R) (height : ℕ)
    (agreement : ∀ p u g, amount p u g = ∑ i, if i.val < height ∧ rk p i = u then
      alpha xp i * report (i,p,g) else 0) :
    ∑ p, mixAt xp amount p = RankedFactors.compactMiddle xp report rk height := by
  unfold mixAt RankedFactors.compactMiddle
  simp only [agreement]

def perPosition (amount : Amounts) (p : Option (Fin 5114)) := mixAt x amount p

theorem field_sum {geo : TableShape.Geometry} {w np nr : ℕ}
    (model : TableShape.Model np w (Fin nr) geo) (ord : Option (Fin np) → ℕ)
    (given : capture model s rows ord) (ok : ∀ r ∈ rows, Ordered r.packed s.rows)
    (size : s.rows ≤ 2^geo.row) (xp : Challenges geo.row (Fin np) → E16)
    (amount : Option (Fin np) → Fin nr → Start → E16)
    (sums : ∀ p r, rows[ord p]? = some r →
      ∀ (u : Fin nr) (g : Start), Folds
        (gather r.packed s.rows u.val (offset g) (full (alpha xp))) (amount p u g)) :
    (∑ p, mixAt xp amount p) =
      RankedFactors.compactMiddle xp model.reported
        (fun p => model.rank (model.slot p)) s.rows := by
  refine mix_eq xp amount model.reported _ _ ?_
  intro p u g
  obtain ⟨r,mem,matchRow⟩ := given p
  have order := ok _ (List.mem_iff_getElem?.mpr ⟨_,mem⟩)
  refine (padded order size u.val (offset g) (alpha xp) (sums p r mem u g)).trans ?_
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases live : i.val < s.rows
  · obtain ⟨eq,read⟩ := matchRow i live
    rw [read,← eq]
    simp only [Fin.val_inj]
  · simp only [live,false_and,ite_false]

theorem batch (len : rows.length = 5115) (valid : ∀ r ∈ rows, ScheduleDirectory.Valid s r)
    (ok : ∀ r ∈ rows, Ordered r.packed s.rows)
    (size : s.rows ≤ 2^(b.lo++b.hi).length)
    {amount : Amounts} (sums : Accumulated b x amount) :
    ∑ p, perPosition b x amount p = RankedFactors.first b x s.rows := by
  unfold RankedFactors.first perPosition
  exact field_sum b.data ordinal (received b len valid) ok size x amount sums

theorem regroup {parts : List (List E16)} {amount : Amounts}
    (count : parts.flatten.length = 5115)
    (given : ∀ p, parts.flatten[ordinal p]? = some (perPosition b x amount p)) :
    (parts.map List.sum).sum = ∑ p, perPosition b x amount p := by
  rw [← List.sum_flatten,← List.ofFn_get parts.flatten,List.sum_ofFn]
  symm
  let e := (finSuccEquiv 5114).symm.trans (finCongr count.symm)
  refine Fintype.sum_equiv e _ _ fun p => ?_
  have idx : (e p).val = ordinal p := by cases p <;> rfl
  have pos := given p
  rw [← idx,List.getElem?_eq_getElem (e p).isLt] at pos
  exact (Option.some.inj pos).symm

def Stored (p : Position) (u start : ℕ) :=
  ∃ g, p.groups[u]? = some g ∧ start ∈ g.starts

theorem absent {p : Position} {u start : ℕ} (missing : ¬Stored p u start) (i : ℕ) :
    column p u i start = 0 := by
  cases h : p.groups[u]? with
  | none => simp [column,h]
  | some g =>
    have out : g.starts.size ≤ g.starts.idxOf start :=
      le_of_not_gt fun hit => missing ⟨g,h,Array.idxOf_lt_size_iff.mp hit⟩
    simp [column,h,out]

theorem skip {p : Position} {u start : ℕ}
    (missing : ¬Stored p u start) (height : ℕ) (w : ℕ → E16) :
    Folds (gather p height u start w) 0 := by
  apply Folds.zero
  intro t mem
  simp only [gather,List.mem_ofFn] at mem
  obtain ⟨i,rfl⟩ := mem
  simp [absent missing]

/-- At each rank the physical fold touches only its set bits. The
extension by zero does not require opening an absent column. -/
def Supplied (amount : Amounts) :=
  ∀ p r, rows[ordinal p]? = some r →
    ∀ (u : Fin 8193) (g : Start),
      (Stored r.packed u.val (offset g) →
        Folds (gather r.packed s.rows u.val (offset g) (full (alpha x))) (amount p u g)) ∧
      (¬Stored r.packed u.val (offset g) → amount p u g = 0)

theorem complete {amount : Amounts} (sums : Supplied b x amount) :
    Accumulated b x amount := by
  intro p r mem u g
  obtain ⟨stored,other⟩ := sums p r mem u g
  by_cases hit : Stored r.packed u.val (offset g)
  · exact stored hit
  · rw [other hit]
    exact skip hit _ _

theorem middle {amount : Amounts} {parts : List (List E16)} {q : PointGrammar.Words}
    (len : rows.length = 5115) (valid : ∀ r ∈ rows, ScheduleDirectory.Valid s r)
    (ok : ∀ r ∈ rows, Ordered r.packed s.rows)
    (size : s.rows ≤ 2^(b.lo++b.hi).length)
    (sums : Supplied b x amount) (count : parts.flatten.length = 5115)
    (given : ∀ p, parts.flatten[ordinal p]? = some (perPosition b x amount p))
    (checked : q 14 = (parts.map List.sum).sum) :
    PointGrammar.Middle (b.array x) q :=
  RankedFactors.middle_check b x (RankedFactors.frozen s rows len)
    (checked.trans ((regroup b x count given).trans (batch b x len valid ok size (complete b x sums))))

end
end RankedRows
