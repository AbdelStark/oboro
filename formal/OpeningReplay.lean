import RowBindings
import ExpansionMasks

/-! Composition of the public scalar opening at the four actual query shapes. -/

namespace OpeningReplay
open FieldPrefix CheckpointCovers IndexedSteps CircleSteps CircleSpace RowBindings
open HashDependencies (Layout Functional Runs)
open ExpansionMasks (Codec Key shape GoodTable scheme blocks)
noncomputable section

set_option maxRecDepth 8192
set_option maxHeartbeats 600000
set_option exponentiation.threshold 512
variable {X K : Type} [Field K] [Fintype K]

variable {m u : Fin 4} {b d : ℕ} {db : DB X}
    {c : Codec X} {t : X → Digest} {parse : Parser (scheme c t)}

abbrev Width (m : Fin 4) := (shape m).width
abbrev Radius (m : Fin 4) := (shape m).radius

structure Queries (m : Fin 4) where
  key : Key
  valid : ExpansionMasks.publicKey key m
  raw : Digest

namespace Queries

variable (c : Codec X) (t : X → Digest) (q : Queries m)

def draw := ExpansionMasks.draws (c.addr q.key) t (shape m)
def indices : List (Index (Width m)) := draw c t q q.raw
def plan := (indices c t q).toFinset.sort (· ≤ ·)
abbrev Slot := Fin (plan c t q).length
def pick (j : Slot c t q) := (plan c t q).get j

theorem include_all (i : Index (Width m)) (hi : i ∈ indices c t q) :
    ∃ j, pick c t q j = i := by
  apply List.get_of_mem
  exact (Finset.mem_sort _).mpr (List.mem_toFinset.mpr hi)

theorem only_drawn (j : Slot c t q) : pick c t q j ∈ indices c t q :=
  List.mem_toFinset.mp ((Finset.mem_sort _).mp (List.get_mem _ j))

theorem miss (good : GoodTable c t) :
    ∀ g : Finset (Index (Width m)), g.card + Radius m < Fintype.card (Index (Width m)) →
      ∃ ys : Finset Digest, ys.card ≤ 2 ^ 118 ∧ ∀ y, (∀ i ∈ draw c t q y, i ∈ g) → y ∈ ys :=
  ExpansionMasks.miss good q.key m q.valid.2

end Queries

structure State (X K : Type) (m : Fin 4) (b : ℕ) where
  src : Reader X (Index (Width m)) K
  weights : Coeff K b
  value : K

def Bad (s : Layout X Digest) (db : DB X) (ι : M31Tower.F →+* K) (a : State X K m b) :=
  Invariant s db ι (Width m) b (Radius m) a.src a.weights a.value

/-- Four low row bits in the order of the four interlevel rounds. -/
def points (z : Fin 4 → K) := [z 0, z 1, z 2, z 3]

/-- The state after the four equality factors have been folded in. -/
def nextState (ι : M31Tower.F →+* K) (a : State X K m (d+1+4))
    (q : Queries m) (β : Queries.Slot c t q → K)
    (r : Reader X (Index (Width u)) (Coeff K 4))
    (z : Fin 4 → K) (value : K) : State X K u (d+1) :=
  ⟨folded (points z) r, update ι d (points z) a.weights (Queries.pick c t q) β, value⟩

/-- Only one symbol and one mixing scalar per *distinct* queried column. -/
inductive Step (ι : M31Tower.F →+* K) (encode : K → List ℕ) (two : (2 : K) ≠ 0)
    (good : GoodTable c t) (parse : Parser (scheme c t)) (db : DB X)
    (dom : Domain (PublicCircle.params ι (Width u)) d (Radius u)) (cap : Radius u < 87382)
    (a : State X K m (d+1+4)) : State X K u (d+1) → Prop where
  | intro (q : Queries m) (r : Reader X (Index (Width u)) (Coeff K 4))
      (symbols β : Queries.Slot c t q → K) (z : Fin 4 → K) (value : K)
      (event : Recorded parse db (seed (scheme c t) a.src (coded ι (Width m) (d+1+4))
        (Radius m) (fun u => a.value = dot a.weights u) (candidate (scheme c t) dom r)
        (Queries.draw c t q) (Queries.miss c t q good)) q.raw)
      (known : ∀ j, Runs (scheme c t) db (a.src (Queries.pick c t q j)) (symbols j))
      (mix : ∀ l i u, List.finRange (Queries.plan c t q).length = l ++ i :: u →
        Draw parse db (mixing (scheme c t) encode (candidate (scheme c t) dom r) (fun _ => false)
          selector (fun v => IndexedSteps.residual a.value a.weights v symbols
            (fun j => CircleGenerator.generator ι (Width m) (d+1+4) (Queries.pick c t q j)))
          β l i) encode (β i))
      (rows : Checks parse db encode two dom cap (points z) r
        (adjusted ι a.weights (Queries.pick c t q) β) (a.value + ∑ j, symbols j * β j) value) :
      Step ι encode two good parse db dom cap a (nextState (c := c) (t := t) ι a q β r z value)

variable {ι : M31Tower.F →+* K} {encode : K → List ℕ} {two : (2 : K) ≠ 0}
    {good : GoodTable c t}
    {dom : Domain (PublicCircle.params ι (Width u)) d (Radius u)} {cap : Radius u < 87382}

theorem advance (fn : Functional db) (safe : ¬ (scheme c t).Collides db)
    (small : Width m ≤ 30) (size : Width u ≤ 30) (pos : 0 < Width u)
    (width : d+1+4 ≤ Width m) {a : State X K m (d+1+4)} {b : State X K u (d+1)}
    (prev : Replay parse db (Bad (scheme c t) db ι a))
    (ok : Step ι encode two good parse db dom cap a b) :
    Replay parse db (Bad (scheme c t) db ι b) := by
  cases ok with
  | intro q r symbols β z value event known mix rows =>
    have ready := combined ι small width r a.weights a.value prev event
      (Queries.pick c t q) (Queries.include_all c t q)
      symbols (fun j => present fn safe (known j)) β
      (List.finRange _) List.mem_finRange mix
    exact successor ι dom fn safe small size pos (points z) width r a.weights
      (Queries.pick c t q) β ready rows

/-- The same deduplication rule is used to check the terminal symbols. -/
inductive Last (ι : M31Tower.F →+* K) (good : GoodTable c t)
    (parse : Parser (scheme c t)) (db : DB X) (a : State X K m b) : Prop where
  | intro (q : Queries m) (coeff : Coeff K b)
      (check : a.value = dot a.weights coeff)
      (event : Recorded parse db (seed (scheme c t) a.src (coded ι (Width m) b)
        (Radius m) (fun u => a.value = dot a.weights u) (fixed (scheme c t) coeff)
        (Queries.draw c t q) (Queries.miss c t q good)) q.raw)
      (agree : ∀ j, Runs (scheme c t) db (a.src (Queries.pick c t q j))
        (coded ι (Width m) b coeff (Queries.pick c t q j))) :
      Last ι good parse db a

omit [Fintype K] in
theorem close (fn : Functional db) (safe : ¬ (scheme c t).Collides db)
    {a : State X K m b} (prev : Replay parse db (Bad (scheme c t) db ι a))
    (ok : Last ι good parse db a) : Replay parse db False := by
  cases ok with
  | intro q coeff check event agree =>
    refine terminal ι coeff a.weights a.value prev event check ?_
    intro i hi
    obtain ⟨j, rfl⟩ := Queries.include_all c t q i hi
    exact present fn safe (agree j)

open M31Tower (E16)
open PublicCircle (embed levels)
open ColumnCells (Column reader Bundle)


def foldedValue (zs : List K) (col : Coeff K zs.length) :=
  ∑ p : Index zs.length, CircleGenerator.eqRow zs p.val * col p

omit [Fintype K] in
theorem recover {s : Layout X Digest} (zs : List K)
    (r : Reader X (Index (Width m)) (Coeff K zs.length))
    (i : Index (Width m)) (col : Coeff K zs.length) (h : Runs s db (r i) col) :
    Runs s db (folded zs r i) (foldedValue zs col) :=
  RowBindings.equality zs r i col h

/-- A single verified bundle supplies all required folded symbols for the
next step, including the last. Its query list need not be deduplicated. -/
theorem bundled (s : Layout X Digest)
    {wire : X → List Bool} {source : ℕ} {root : Digest} (q : Queries m)
    (zs : List E16) {values : ℕ → Column (2^zs.length)}
    (valid : Bundle wire source db (Width m) root values ((Queries.indices c t q).map Fin.val))
    (j : Queries.Slot c t q) :
    let i := Queries.pick c t q j
    Runs s db (folded zs (reader wire source (2^zs.length) (Width m) root) i)
      (foldedValue zs (values i.val)) := by
  let i := Queries.pick c t q j
  have query : i.val ∈ (Queries.indices c t q).map Fin.val :=
    List.mem_map.mpr ⟨i, Queries.only_drawn c t q j, rfl⟩
  have found := ColumnCells.individual s valid i query
  exact recover (m := m) zs
    (reader wire source (2^zs.length) (Width m) root) i (values i.val) found


/-- The registered matrix fixes the entire first folded word, independently
of what the compressed database happens to contain. -/
def registered (X : Type) (ι : M31Tower.F →+* K)
    (a v : Coeff K b) (total : K) : State X K m b :=
  ⟨fun i => .done (coded ι (Width m) b a i), v, total⟩

omit [Fintype K] in
theorem distinct (small : Width m ≤ 30) (pos : 0 < Width m)
    (dom : Domain (PublicCircle.params ι (Width m)) d (Radius m)) :
    Separated (coded ι (Width m) (d+1)) (Radius m) := by
  intro a b g size agree
  have equal : (fun _ : Unit => row (d+1) a) = (fun _ => row (d+1) b) := by
    refine separated dom _ _ g size ?_
    intro i hi
    funext j
    exact (CircleGenerator.linear ι (Width m) d small pos i a).trans
      ((agree i hi).trans (CircleGenerator.linear ι (Width m) d small pos i b).symm)
  funext j
  have h := congrFun equal ()
  change row (d+1) a = row (d+1) b at h
  exact (read _ a j).symm.trans ((congrArg (fun r => CircleSteps.entry (d+1) r j.val) h).trans
    (read _ b j))

omit [Fintype K] in
theorem initial (fn : Functional db) (safe : ¬ (scheme c t).Collides db)
    (small : Width m ≤ 30) (pos : 0 < Width m)
    (dom : Domain (PublicCircle.params ι (Width m)) d (Radius m))
    (a v : Coeff K (d+1)) (total : K)
    (bad : Replay parse db (total ≠ dot v a)) :
    Replay parse db (Bad (scheme c t) db ι (registered (m := m) X ι a v total)) := by
  have near : Near (coded ι (Width m) (d+1)) (Radius m)
      (snapshot (scheme c t) (registered (m := m) X ι a v total).src db) a := by
    refine ⟨Finset.univ, ?_, ?_⟩
    · rw [Finset.card_univ]
      exact Nat.le_add_right _ _
    · intro i _
      exact present fn safe (.done _)
  exact bad.implies fun w b close => (IndexedSteps.unique (distinct small pos dom) near close) ▸ w

def Failure (a v : Coeff K b) (sum factor : K) := sum ≠ factor * dot v a
def Accepted (sum factor reported : K) := sum = factor * reported

omit [Fintype K] in
theorem loss {a v : Coeff K b} {sum factor reported : K}
    (wrong : Replay parse db (Failure a v sum factor)) (check : Accepted sum factor reported) :
    Replay parse db (reported ≠ dot v a) :=
  terminalStep (actual := dot v a) wrong check

local instance : Fintype E16 := @Fintype.ofFinite E16 M31Tower.finite

/-- All three 4-round transitions and the terminal test. The opening
uses exactly the domains, field and sample counts of the public tiles. -/
theorem composed (fn : Functional db) (safe : ¬ (scheme c t).Collides db)
    (a v : Coeff E16 18) (reported factor sum : E16)
    (b : State X E16 1 14) (f : State X E16 2 10)
    (g : State X E16 3 6)
    (wrong : Replay parse db (Failure a v sum factor)) (check : Accepted sum factor reported)
    (ab : Step embed FieldDraw.encode M31Tower.two good parse db
      (u := 1) (d := 13) levels.2.1 (by decide) (registered (m := 0) X embed a v reported) b)
    (bf : Step embed FieldDraw.encode M31Tower.two good parse db
      (u := 2) (d := 9) levels.2.2.1 (by decide) b f)
    (fg : Step embed FieldDraw.encode M31Tower.two good parse db
      (u := 3) (d := 5) levels.2.2.2 (by decide) f g)
    (last : Last embed good parse db g) : Replay parse db False := by
  have prev := initial (m := 0) (d := 17) (ι := embed) fn safe (by decide) (by decide)
    levels.1 a v reported (loss wrong check)
  have first := advance fn safe (by decide) (by decide) (by decide) (by decide) prev ab
  have second := advance fn safe (by decide) (by decide) (by decide) (by decide) first bf
  have third := advance fn safe (by decide) (by decide) (by decide) (by decide) second fg
  exact close fn safe third last

end
end OpeningReplay
