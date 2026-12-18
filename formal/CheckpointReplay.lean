import CheckpointCovers
import TranscriptHistory

/-! Composition rules for replay. Every step consumes a recorded probe
on the first answer, even when later field blocks are needed. -/

namespace CheckpointCovers

open HashDependencies FieldPrefix IndexedSteps IndexedClaims
variable {X I J S A K : Type} {s : Layout X Digest} {parse : Parser s} {d : DB X}

theorem Replay.implies {a b : Prop} (p : Replay parse d a) (f : a → b) : Replay parse d b := by
  cases p with
  | start h => exact .start (f h)
  | step ready recd next => exact .step ready recd (fun h k => f (next h k))

def Draw (parse : Parser s) (d : DB X) (p : Probe s) (encode : K → List ℕ) (z : K) :=
  ∃ y, Recorded parse d p y ∧ accepted y <+: encode z

variable {encode : K → List ℕ} [Field K] [Fintype I] [Fintype J]

section
variable [DecidableEq I] {src : Candidate s A} {row : I → Bool} {bits : J → I → Bool}
    {data : A → J → K} {x : I → K}

/-- Any prefix of actual mixing draws can serve as the next input. -/
theorem liveAfter (done todo : List I)
    (start : Replay parse d (∀ a, src.has d a → Live (mix row bits (data a)) x done))
    (seen : ∀ l i r, todo = l ++ i :: r →
      Draw parse d (mixing s encode src row bits data x (done ++ l) i) encode (x i)) :
    Replay parse d (∀ a, src.has d a → Live (mix row bits (data a)) x (done ++ todo)) := by
  induction todo generalizing done with
  | nil => simpa only [List.append_nil] using start
  | cons i rest ih =>
    have step := seen [] i rest rfl
    rw [List.append_nil] at step
    obtain ⟨y, recd, limb⟩ := step
    have more : Replay parse d
        (∀ a, src.has d a → Live (mix row bits (data a)) x (done ++ [i])) := by
      refine .step start recd ?_
      intro _ guard a ha
      by_contra stopped
      refine guard ⟨x i, limb, a, ha, ?_⟩
      intro z eq
      by_contra nz
      apply stopped
      refine ⟨_, ?_, nz⟩
      intro j hj
      by_cases ji : j = i
      · simp [ji]
      · simp [ji, eq j (by simpa [ji] using hj)]
    have pass : ∀ l j r, rest = l ++ j :: r →
        Draw parse d (mixing s encode src row bits data x ((done ++ [i]) ++ l) j) encode (x j) := by
      intro l j r h
      simpa only [List.append_assoc, List.cons_append, List.nil_append] using
        seen (i :: l) j r (by simp [h])
    simpa only [List.append_assoc, List.cons_append, List.nil_append] using
      ih (done ++ [i]) more pass

theorem mixed (order : List I) (all : ∀ i, i ∈ order) (inj : Function.Injective bits)
    (wrong : Replay parse d (∀ a, src.has d a → ∃ j, data a j ≠ 0))
    (seen : ∀ l i r, order = l ++ i :: r →
      Draw parse d (mixing s encode src row bits data x l i) encode (x i)) :
    Replay parse d (∀ a, src.has d a → mix row bits (data a) x ≠ 0) := by
  have start : Replay parse d (∀ a, src.has d a → Live (mix row bits (data a)) x []) := by
    refine wrong.implies ?_
    intro h a ha
    obtain ⟨j, bad⟩ := h a ha
    obtain ⟨v, nz⟩ := separates row inj bad
    exact ⟨v, by simp, nz⟩
  have live := liveAfter [] order start seen
  refine live.implies ?_
  intro h a ha
  obtain ⟨v, eq, nz⟩ := h a ha
  rwa [show v = x from funext fun i => eq i (all i)] at nz

end

section Groups
open Polynomial
variable [DecidableEq I]

/-- The unreduced discrepancy is in one padded cell. Take 'bits' to be
IndexedClaims.cell, whose injectivity is IndexedClaims.distinct. -/
theorem evaluation (row : I → Bool) (bits : J → I → Bool) (inj : Function.Injective bits)
    (w m : J → K[X]) (reported : J → K) (q : K[X])
    (degree : ∀ j, (w j).natDegree ≤ 14 ∧ (m j).natDegree ≤ 14)
    (bound : q.natDegree ≤ 28) (x : I → K) (check : q.coeff 14 = mix row bits reported x)
    (order : List I) (all : ∀ i, i ∈ order) (wrong : ∃ j, reported j ≠ groupSum (w j) (m j))
    (seen : ∀ l i r, order = l ++ i :: r →
      Draw parse d (mixing s encode (fixed s ()) row bits
        (fun _ j => reported j - groupSum (w j) (m j)) x l i) encode (x i))
    {z : K}
    (sample : Draw parse d
      (point s encode row bits x w m reported q degree bound check) encode z) :
    Replay parse d (q.eval z ≠ (honestQ row bits x w m).eval z) := by
  obtain ⟨j, bad⟩ := wrong
  have residual := mixed order all inj (.start fun _ _ => ⟨j, sub_ne_zero.mpr bad⟩) seen
  obtain ⟨y, recd, limb⟩ := sample
  exact .step (residual.implies (fun h => h () rfl)) recd (fun _ guard eq => guard ⟨z, limb, eq⟩)

end Groups

theorem productStep (two : (2 : K) ≠ 0) (a b c g : J → K) (p q t : K)
    (wrong : Replay parse d (p+q ≠ product a b c g 0 + product a b c g 1)) {z : K}
    (sample : Draw parse d (productRound s encode two a b c g p q t) encode z) :
    Replay parse d ((poly p q t).eval z ≠ product a b c g z) := by
  obtain ⟨y, recd, limb⟩ := sample
  exact .step wrong recd (fun _ guard eq => guard ⟨z, limb, eq⟩)

theorem terminalStep {sum factor reported actual : K}
    (wrong : Replay parse d (sum ≠ factor * actual)) (accept : sum = factor * reported) :
    Replay parse d (reported ≠ actual) :=
  wrong.implies (fun h => IndexedClaims.terminal h accept)

section Recursion

open CircleSteps in
theorem rowStep [Fintype K] (two : (2 : K) ≠ 0) {n e : ℕ} {x : I → K}
    (dom : Domain x n e) (cap : e < 87382) (r : Reader X I (Pair (J → K)))
    (p q t : K) (u v : Cells J n → K)
    (wrong : Replay parse d (∀ a : Pair (Rows K J n), Near (both x) e (snapshot s r d) a →
      p + q ≠ (∑ i, unpack a.1 i * u i) + (∑ i, unpack a.2 i * v i))) {z : K}
    (sample : Draw parse d (rowRound s encode two dom cap r p q t u v) encode z) :
    Replay parse d (∀ b : Rows K J n,
      Near (book x) e (snapshot s (fun i => map (symbol z) (r i)) d) b →
      (poly p q t).eval z ≠ value u v z b) := by
  obtain ⟨y, recd, limb⟩ := sample
  refine .step wrong recd ?_
  intro _ guard b near eq
  exact guard ⟨z, limb, _, b, available s _ _, near, eq⟩

set_option exponentiation.threshold 512
variable {e : ℕ} {r : Reader X I S} {book : A → I → S} {right : A → Prop}
    {next : Candidate s A} {draws : Digest → List I}
    {miss : ∀ g : Finset I, g.card + e < Fintype.card I →
      ∃ ys : Finset Digest, ys.card ≤ 2 ^ 118 ∧ ∀ y, (∀ i ∈ draws y, i ∈ g) → y ∈ ys}

theorem sampled {y : Digest}
    (wrong : Replay parse d (∀ a, Near book e (snapshot s r d) a → ¬ right a))
    (recd : Recorded parse d (seed s r book e right next draws miss) y) :
    Replay parse d (∀ a, next.has d a → right a →
      ¬ ∀ i ∈ draws y, snapshot s r d i = some (book a i)) := by
  refine .step wrong recd ?_
  intro _ guard a ha ok eq
  exact guard ⟨_, a, available s r d, ha, ok, eq⟩

theorem lastSeed {y : Digest} (a : A)
    (wrong : Replay parse d (∀ b, Near book e (snapshot s r d) b → ¬ right b))
    (recd : Recorded parse d (seed s r book e right (fixed s a) draws miss) y)
    (ok : right a) (agree : ∀ i ∈ draws y, snapshot s r d i = some (book a i)) :
    Replay parse d False :=
  (sampled wrong recd).implies (fun h => h a rfl ok agree)

end Recursion

set_option exponentiation.threshold 512

/-- T indexes the distinct sampled columns. Their generator rows
need only agree with the code on those indices, including repeats. -/
theorem interlevel {T : Type} [Fintype T] [DecidableEq T]
    {e : ℕ} {r : Reader X I K} {book : (J → K) → I → K}
    (rhs : K) (w : J → K) (next : Candidate s (J → K))
    {draws : Digest → List I}
    {miss : ∀ g : Finset I, g.card + e < Fintype.card I →
      ∃ ys : Finset Digest, ys.card ≤ 2 ^ 118 ∧ ∀ y, (∀ i ∈ draws y, i ∈ g) → y ∈ ys}
    {y : Digest}
    (wrong : Replay parse d (∀ a, Near book e (snapshot s r d) a → rhs ≠ dot w a))
    (recd : Recorded parse d
      (seed s r book e (fun a => rhs = dot w a) next draws miss) y)
    (pick : T → I) (picked : ∀ i ∈ draws y, ∃ t, pick t = i)
    (g : T → J → K) (linear : ∀ t a, book a (pick t) = dot (g t) a)
    (symbols : T → K) (known : ∀ t, snapshot s r d (pick t) = some (symbols t))
    (β : T → K) (order : List T) (all : ∀ t, t ∈ order)
    (seen : ∀ l i u, order = l ++ i :: u →
      Draw parse d (mixing s encode next (fun _ => false) selector
        (fun a => residual rhs w a symbols g) β l i) encode (β i)) :
    Replay parse d (∀ a, next.has d a →
      rhs + ∑ t, symbols t * β t ≠ dot (fun j => w j + ∑ t, β t * g t j) a) := by
  have residual_wrong : Replay parse d
      (∀ a, next.has d a → ∃ j, residual rhs w a symbols g j ≠ 0) := by
    refine (sampled wrong recd).implies ?_
    intro h a near
    by_cases ok : rhs = dot w a
    · by_contra! same
      apply h a near ok
      intro i hi
      obtain ⟨t, rfl⟩ := picked i hi
      have eq : symbols t = dot (g t) a := sub_eq_zero.mp (same (some t))
      rw [known, linear, eq]
    · exact ⟨none, sub_ne_zero.mpr ok⟩
  have result := mixed order all IndexedSteps.injective residual_wrong seen
  refine result.implies ?_
  intro h a near ok
  apply h a near
  rw [batch, ok, sub_self]

open TranscriptHistory in
/-- Recover a probe after the ordinary chain walk and grammar check.
The evidence condition only concerns the positive test. -/
theorem linked {initial : X → Bool} {x : X} {y : Digest} {i : Fin 336}
    {hist : Log X} {fuel : ℕ} {p : Probe s} {check : Log X → Decoder X Digest (Probe s)}
    (mem : (x,y) ∈ d) (parser : parse i x = backward s initial check fuel x [])
    (path : Prefix s initial d x hist) (bound : hist.length ≤ fuel)
    (run : Runs s (slice s d x) (check hist) p)
    (localTest : p.test d y → p.test (slice s d x) y) : Recorded parse d p y := by
  refine ⟨x, i, mem, ?_, localTest⟩
  rw [parser]
  exact recover path bound (visible path) (by rwa [List.append_nil])

section Local
open TranscriptHistory ReachableColumns

variable {x : X} {r : Reader X I S}

def Visible (s : Layout X Digest) (r : Reader X I S) (d : DB X) (x : X) :=
  ∀ i v, Runs s d (r i) v → Runs s (slice s d x) (r i) v

omit [Fintype I] in
theorem merkle (wire : X → List Bool) (leaf : I → X → Option S)
    (slots : ∀ a, s.inputs a = pointers (wire a)) {hist : Log X} {initial : X → Bool}
    (chain : Prefix s initial d x hist) {a : Record X Digest} (member : a ∈ hist)
    {root : Digest} (link : root ∈ s.inputs a.1) (dirs : I → List Bool) :
    Visible s (fun i => path wire (leaf i) (dirs i) root) d x := by
  intro i v run
  refine ReachableColumns.localize s wire (leaf i) slots ?_ run
  intro b mem eq
  apply subslice s (TranscriptHistory.visible chain member)
  exact (mem_slice s).mpr (.root mem (.inl (eq.symm ▸ link)))

omit [Fintype I] in
theorem Visible.map {T : Type} (h : Visible s r d x) (g : S → T) :
    Visible s (fun i => CheckpointCovers.map g (r i)) d x := by
  intro i v run
  obtain ⟨u, ok, rfl⟩ := (mapped (r i) g v).mp run
  exact (mapped (r i) g (g u)).mpr ⟨u, h i u ok, rfl⟩

omit [Fintype I] in
theorem Visible.support {w : Table I S} (h : Visible s r d x) (hw : Supports s r d w) :
    Supports s r (slice s d x) w := fun i v eq => h i v (hw i v eq)

def Candidate.Visible (next : Candidate s A) (d : DB X) (x : X) :=
  ∀ a, next.has d a → next.has (slice s d x) a

theorem visibleDecoded {B : Type} (h : Visible s r d x)
    (book : B → I → S) (e : ℕ) (sep : Separated book e) (flatten : B → A) :
    (decoded s r book e sep flatten).Visible d x := by
  rintro a ⟨w, b, hw, near, eq⟩
  exact ⟨w, b, h.support hw, near, eq⟩

set_option exponentiation.threshold 512

theorem visibleSeed (h : Visible s r d x) {next : Candidate s A}
    (hn : next.Visible d x) (book : A → I → S) (e : ℕ) (right : A → Prop)
    (draws : Digest → List I)
    (miss : ∀ g : Finset I, g.card + e < Fintype.card I →
      ∃ ys : Finset Digest, ys.card ≤ 2 ^ 118 ∧ ∀ y, (∀ i ∈ draws y, i ∈ g) → y ∈ ys)
    (y : Digest) :
    let p := seed s r book e right next draws miss
    p.test d y → p.test (slice s d x) y := by
  rintro p ⟨w, a, hw, ha, ok, eq⟩
  exact ⟨w, a, h.support hw, hn a ha, ok, eq⟩

theorem visibleMix [DecidableEq I] {src : Candidate s A} (h : src.Visible d x)
    (row : I → Bool) (bits : J → I → Bool) (data : A → J → K)
    (values : I → K) (done : List I) (i : I) (y : Digest) :
    let p := mixing s encode src row bits data values done i
    p.test d y → p.test (slice s d x) y := by
  rintro p ⟨v, limb, a, ha, k⟩
  exact ⟨v, limb, a, h a ha, k⟩

open CircleSteps in
theorem visibleRow [Fintype K] (two : (2 : K) ≠ 0) {n e : ℕ} {cols : I → K}
    (dom : Domain cols n e) (cap : e < 87382) {reader : Reader X I (Pair (J → K))}
    (h : Visible s reader d x) (p q t : K) (u v : Cells J n → K) (y : Digest) :
    let c := rowRound s encode two dom cap reader p q t u v
    c.test d y → c.test (slice s d x) y := by
  rintro c ⟨z, limb, w, b, hw, near, eq⟩
  exact ⟨z, limb, w, b, (h.map (symbol z)).support hw, near, eq⟩

end Local

end CheckpointCovers

#print axioms CheckpointCovers.evaluation
#print axioms CheckpointCovers.interlevel
#print axioms CheckpointCovers.rowStep
#print axioms CheckpointCovers.linked
