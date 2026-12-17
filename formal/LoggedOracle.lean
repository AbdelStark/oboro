import DecodedProjection

/-! A coherent fixed-budget oracle program with a protected record of adaptively selected calls. -/

namespace LoggedOracle

open Finset Cslib Cslib.Quantum Cslib.Crypto.QROM
open scoped BigOperators
noncomputable section
set_option maxHeartbeats 600000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {X Y W : Type} [Fintype X] [Fintype Y] [Fintype W] [AddCommGroup Y] {q : ℕ}

abbrev Tape (X Y : Type) (q : ℕ) := Fin q → X × Y
abbrev Basis (X Y W : Type) (q : ℕ) := X × Y × W × Tape X Y q
abbrev State (X Y W : Type) [Fintype X] [Fintype Y] [Fintype W] (q : ℕ) :=
  ValueState X Y (W × Tape X Y q)

abbrev Gate (X Y W : Type) [Fintype X] [Fintype Y] [Fintype W] (q : ℕ) :=
  Tape X Y q → ValueState X Y W →ₗᵢ[ℂ] ValueState X Y W

private def sectionAt (ψ : State X Y W q) (t : Tape X Y q) : ValueState X Y W :=
  WithLp.toLp 2 fun (x,y,w) => ψ.ofLp (x,y,w,t)

omit [AddCommGroup Y] in
private theorem norm_sq (ψ : State X Y W q) :
    ‖ψ‖ ^ 2 = ∑ t, ‖sectionAt ψ t‖ ^ 2 := by
  let e : (Tape X Y q × X × Y × W) ≃ Basis X Y W q :=
    { toFun := fun (t,x,y,w) => (x,y,w,t)
      invFun := fun (x,y,w,t) => (t,x,y,w)
      left_inv := fun _ => rfl
      right_inv := fun _ => rfl }
  rw [EuclideanSpace.norm_sq_eq, ← e.sum_comp, Fintype.sum_prod_type]
  exact sum_congr rfl fun t _ => (EuclideanSpace.norm_sq_eq (sectionAt ψ t)).symm

/-- All work, including the next query, may depend on the complete record. -/
private def control (g : Gate X Y W q) : State X Y W q →ₗᵢ[ℂ] State X Y W q where
  toFun ψ := WithLp.toLp 2 fun (x,y,w,t) => (g t (sectionAt ψ t)).ofLp (x,y,w)
  map_add' ψ φ := by
    ext ⟨x,y,w,t⟩
    change (g t (sectionAt ψ t + sectionAt φ t)).ofLp (x,y,w) = _
    rw [map_add]
    rfl
  map_smul' c ψ := by
    ext ⟨x,y,w,t⟩
    change (g t (c • sectionAt ψ t)).ofLp (x,y,w) = _
    rw [map_smul]
    rfl
  norm_map' ψ := by
    apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
    rw [norm_sq, norm_sq]
    refine sum_congr rfl fun t _ => ?_
    change ‖g t (sectionAt ψ t)‖ ^ 2 = _
    rw [LinearIsometry.norm_map]

omit [AddCommGroup Y] in
private theorem origin (g : Gate X Y W q) (ψ : State X Y W q) (a : Basis X Y W q)
    (hit : (control g ψ).ofLp a ≠ 0) :
    ∃ x y w, ψ.ofLp (x,y,w,a.2.2.2) ≠ 0 := by
  obtain ⟨x,y,w,t⟩ := a
  by_contra! h
  have zero : sectionAt ψ t = 0 := by
    ext ⟨x',y',w'⟩
    exact h x' y' w'
  apply hit
  change (g t (sectionAt ψ t)).ofLp (x,y,w) = _
  rw [zero, map_zero]
  rfl

/-- Before a saved call exchange the active response with the blank one.
Afterwards store the address too, restoring the original response register. -/
private def exchange (i : Fin q) (both : Bool) : Basis X Y W q → Basis X Y W q
  | (x,y,w,t) =>
    (if both then (t i).1 else x, (t i).2, w,
      Function.update t i (if both then x else (t i).1, y))

variable (save : Fin q → W → Bool) (start : X) (initialWork : W)
    (g : ℕ → Gate X Y W q)

private def choose (i : Fin q) (both : Bool) (a : Basis X Y W q) :=
  if save i a.2.2.1 then exchange i both a else a

omit [Fintype X] [Fintype Y] [Fintype W] [AddCommGroup Y] in
private theorem choose_twice (i : Fin q) (both : Bool) :
    Function.Involutive (choose (X := X) (Y := Y) save i both) := by
  rintro ⟨x,y,w,t⟩
  cases hs : save i w <;> cases both <;> simp [choose, hs, exchange]

private def move (n : ℕ) (both : Bool) : Basis X Y W q ≃ Basis X Y W q :=
  if h : n < q then
    ⟨choose save ⟨n,h⟩ both, choose save ⟨n,h⟩ both,
      choose_twice _ _ _, choose_twice _ _ _⟩
  else Equiv.refl _

private def perm (n : ℕ) (both : Bool) : State X Y W q →ₗᵢ[ℂ] State X Y W q :=
  (LinearIsometryEquiv.piLpCongrLeft 2 ℂ ℂ (move save n both)).toLinearIsometry

private def initial : Basis X Y W q := (start,0,initialWork,fun _ => (start,0))

open Classical in
private def seed : State X Y W q := EuclideanSpace.single (initial start initialWork) 1

/-- Each nontape gate reads the tape as a control. Unrecorded queries
have the ordinary value-oracle action on an arbitrary quantum state. -/
def program : QuantumOracleAlg X Y (W × Tape X Y q) where
  queries := q
  init := seed start initialWork
  unitary
    | 0 => perm save 0 false
    | n+1 => (perm save (n+1) false).comp ((control (g n)).comp (perm save n true))

private def raw (h : X → Y) : ℕ → State X Y W q
  | 0 => seed start initialWork
  | n+1 => control (g n) (perm save n true (valueOracle addStep h
        (perm save n false (raw h n))))

private theorem run (h : X → Y) (n : ℕ) :
    (program save start initialWork g).runAt addStep h n =
      perm save n false (raw save start initialWork g h n) := by
  induction n with
  | zero => simp only [QuantumOracleAlg.runAt, runValue, raw, program]
  | succ n ih =>
    unfold QuantumOracleAlg.runAt at *
    simp only [runValue, ih, raw]
    rfl

omit [AddCommGroup Y] in
private theorem perm_apply (n : ℕ) (both : Bool) (ψ : State X Y W q) (a : Basis X Y W q) :
    (perm save n both ψ).ofLp a = ψ.ofLp
      (if h : n < q then choose save ⟨n,h⟩ both a else a) := by
  change ψ.ofLp ((move save n both).symm a) = _
  unfold move
  by_cases h : n < q
  · rw [dite_eq_left h, dite_eq_left h]
    rfl
  · rw [dite_eq_right h, dite_eq_right h]
    rfl

/-- For every value of the work control, the two exchanges and
one query implement either a clean record or the original XOR. -/
theorem update_amplitude (h : X → Y) (i : Fin q) (ψ : State X Y W q)
    (x : X) (y : Y) (w : W) (t : Tape X Y q) :
    (perm save i.val true (valueOracle addStep h (perm save i.val false ψ))).ofLp
      (x,y,w,t) = if save i w then ψ.ofLp ((t i).1,y,w,
        Function.update t i (x,(t i).2 - h (t i).1)) else ψ.ofLp (x,y-h x,w,t) := by
  cases hs : save i w <;>
    simp [perm_apply, choose, hs, exchange, valueOracle_apply, addStep_apply]

private def Invariant (h : X → Y) (n : ℕ) (a : Basis X Y W q) : Prop :=
  (n = 0 → a.1 = start) ∧ ∀ i : Fin q,
    let pair := a.2.2.2 i
    if i.val < n then
      (h pair.1 = pair.2 ∧ (i.val = 0 → pair.1 = start)) ∨
        (i.val ≠ 0 ∧ pair = (start,0))
    else pair = (start,0)

private theorem seed_hit (a : Basis X Y W q)
    (hit : (seed start initialWork).ofLp a ≠ 0) : a = initial start initialWork := by
  classical
  by_contra bad
  exact hit (by simp [seed, EuclideanSpace.single, bad])

private theorem valid (firstCall : ∀ (i : Fin q), i.val = 0 → ∀ w, save i w = true)
    (h : X → Y) (n : ℕ) (bound : n ≤ q) (a : Basis X Y W q)
    (hit : (raw save start initialWork g h n).ofLp a ≠ 0) : Invariant start h n a := by
  induction n generalizing a with
  | zero =>
    rw [raw] at hit
    rw [seed_hit start initialWork a hit]
    simp [Invariant, initial]
  | succ n ih =>
    let i : Fin q := ⟨n,bound⟩
    rw [raw] at hit
    obtain ⟨x,y,w,active⟩ := origin _ _ a hit
    rw [update_amplitude save h i] at active
    refine ⟨by simp, fun j => ?_⟩
    by_cases keep : save i w = true
    · rw [ite_eq_left keep] at active
      obtain ⟨first,prior⟩ := ih (by omega) _ active
      by_cases same : j = i
      · subst j
        have blank := prior i
        simp [i] at blank
        simp only [i, Nat.lt_succ_self, ↓reduceIte]
        exact Or.inl ⟨(sub_eq_zero.mp blank.2).symm,first⟩
      · have diff : j.val ≠ n := fun he => same (Fin.ext he)
        have earlier : j.val < n ↔ j.val < n + 1 := by omega
        simpa only [Function.update_of_ne same, earlier] using prior j
    · rw [ite_eq_right keep] at active
      have prior := (ih (by omega) _ active).2 j
      by_cases same : j = i
      · subst j
        have ne : i.val ≠ 0 := fun h0 => keep (firstCall i h0 w)
        simp only [i, Nat.lt_succ_self, ↓reduceIte]
        exact Or.inr ⟨ne,by simpa [i] using prior⟩
      · have diff : j.val ≠ n := fun he => same (Fin.ext he)
        have earlier : j.val < n ↔ j.val < n + 1 := by omega
        simpa only [earlier] using prior

/-- Amplitudes at a fixed classical record, just before a query or
after its exchange but before the work gate. -/
def before (h : X → Y) (n : ℕ) (t : Tape X Y q) :=
  sectionAt (raw save start initialWork g h n) t

def after (h : X → Y) (n : ℕ) (t : Tape X Y q) :=
  sectionAt (perm save n true (valueOracle addStep h
    (perm save n false (raw save start initialWork g h n)))) t

theorem advance (h : X → Y) (n : ℕ) (t : Tape X Y q) :
    before save start initialWork g h (n+1) t =
    g n t (after save start initialWork g h n t) := rfl

theorem finalSection (h : X → Y) (t : Tape X Y q) (x : X) (y : Y) (w : W) :
    ((program save start initialWork g).runAt addStep h q).ofLp (x,y,w,t) =
    (before save start initialWork g h q t).ofLp (x,y,w) := by
  rw [run,perm_apply,dite_eq_right (lt_irrefl q)]
  rfl

theorem unmarked (h : X → Y) (i : Fin q) (t : Tape X Y q) (none : ∀ w, save i w = false) :
    after save start initialWork g h i t =
    valueOracle addStep h (before save start initialWork g h i t) := by
  ext ⟨x,y,w⟩
  rw [valueOracle_apply,addStep_apply]
  have a := update_amplitude save h i (raw save start initialWork g h i) x y w t
  simp only [none w,Bool.false_eq_true,↓reduceIte] at a
  exact a

theorem marked (h : X → Y) (i : Fin q) (t : Tape X Y q) (x : X) (y : Y) (w : W)
    (yes : save i w = true) (blank : t i = (start,0)) :
    (after save start initialWork g h i (Function.update t i (x,h x))).ofLp (start,y,w) =
    (before save start initialWork g h i t).ofLp (x,y,w) := by
  have a := update_amplitude save h i (raw save start initialWork g h i)
    start y w (Function.update t i (x,h x))
  simp only [yes,↓reduceIte,Function.update_self,sub_self,Function.update_idem,
    ← blank,Function.update_eq_self] at a
  exact a

open Classical in
theorem beginning (h : X → Y) (p : 0 < q)
    (yes : ∀ w, save ⟨0,p⟩ w = true) :
    after save start initialWork g h 0
      (Function.update (fun _ => (start,0)) ⟨0,p⟩ (start,h start)) =
      EuclideanSpace.single (start,0,initialWork) 1 := by
  let i : Fin q := ⟨0,p⟩
  ext ⟨x,y,w⟩
  by_cases eq : x = start
  · subst x
    have a := marked save start initialWork g h i (fun _ => (start,0)) start y w (yes w) rfl
    change (after save start initialWork g h i _).ofLp _ = _
    rw [a]
    simp [i,before,sectionAt,raw,seed,EuclideanSpace.single,initial]
  have no := update_amplitude save h i (raw save start initialWork g h i)
    x y w (Function.update (fun _ => (start,0)) i (start,h start))
  have distinct : Function.update (fun _ => (start,(0 : Y))) i (x,0) ≠ fun _ => (start,0) := by
    intro he
    exact eq (by simpa using congrArg (fun t => (t i).1) he)
  simp only [i] at distinct
  simpa [i,yes,raw,seed,initial,EuclideanSpace.single,distinct,after,sectionAt,eq] using no


open Classical in
theorem empty (h : X → Y) (t : Tape X Y q) :
    before save start initialWork g h 0 t =
    if t = (fun _ => (start,0)) then EuclideanSpace.single (start,0,initialWork) 1 else 0 := by
  ext ⟨x,y,w⟩
  by_cases eq : t = fun _ => (start,0) <;>
    simp [before,sectionAt,raw,seed,initial,EuclideanSpace.single,eq]

theorem unwritten (firstCall : ∀ i : Fin q, i.val = 0 → ∀ w, save i w = true)
    (h : X → Y) (i : Fin q) (t : Tape X Y q) (x : X) (y : Y) (w : W)
    (active : (before save start initialWork g h i t).ofLp (x,y,w) ≠ 0) :
    t i = (start,0) := by
  have inv := (valid save start initialWork g firstCall h i.val i.isLt.le (x,y,w,t) active).2 i
  simpa using inv

theorem coherentAt (h : X → Y) (i : Fin q) (t : Tape X Y q)
    (x : X) (y : Y) (w : W) (no : save i w = false) :
    (after save start initialWork g h i t).ofLp (x,y,w) =
    (before save start initialWork g h i t).ofLp (x,y-h x,w) := by
  have eq := update_amplitude save h i (raw save start initialWork g h i) x y w t
  rw [ite_eq_right (by simp [no])] at eq
  exact eq

open Classical in
/-- Look up a measured address. Leave all other registers coherent. -/
theorem collapseAt (firstCall : ∀ i : Fin q, i.val = 0 → ∀ w, save i w = true)
    (h : X → Y) (i : Fin q) (t : Tape X Y q) (x : X) (y : Y) (w : W)
    (yes : save i w = true) :
    (after save start initialWork g h i t).ofLp (x,y,w) =
    if h (t i).1 = (t i).2 ∧ x = start then
      (before save start initialWork g h i (Function.update t i (start,0))).ofLp ((t i).1,y,w)
    else 0 := by
  have eq := update_amplitude save h i (raw save start initialWork g h i) x y w t
  rw [ite_eq_left yes] at eq
  refine eq.trans ?_
  split
  · rename_i hit
    rw [hit.2,hit.1,sub_self]
    rfl
  · rename_i c
    by_contra active
    have blank := unwritten save start initialWork g firstCall h i
      (Function.update t i (x,(t i).2-h (t i).1)) (t i).1 y w active
    rw [Function.update_self,Prod.mk.injEq] at blank
    exact c ⟨(sub_eq_zero.mp blank.2).symm,blank.1⟩

variable (pos : 0 < q)

open Classical in
/-- Blank slots reuse the first valid answer. A real call to the
initial address also has this answer, even if its digest is zero. -/
def saved (j : Fin q) (a : Basis X Y W q) : X × Y :=
  let t := a.2.2.2
  if (t j).1 = (t ⟨0,pos⟩).1 then t ⟨0,pos⟩ else t j

theorem normalized : ‖(program save start initialWork g).init‖ = 1 := by
  classical
  simp only [program, seed, EuclideanSpace.single, PiLp.norm_single, norm_one]

theorem recorded (first : ∀ w, save ⟨0,pos⟩ w = true) (h : X → Y) (a : Basis X Y W q)
    (hit : ((program save start initialWork g).runAt addStep h q).ofLp a ≠ 0)
    (j : Fin q) : h (saved pos j a).1 = (saved pos j a).2 ∧
      (j.val = 0 → (saved pos j a).1 = start) := by
  rw [run, perm_apply, dite_eq_right (lt_irrefl q)] at hit
  have inv := (valid save start initialWork g
    (fun i eq => by rw [show i = ⟨0,pos⟩ from Fin.ext eq]; exact first) h q le_rfl a hit).2
  have zero := inv ⟨0,pos⟩
  simp [pos] at zero
  have slot := inv j
  simp only [j.isLt, ↓reduceIte] at slot
  unfold saved
  dsimp only
  split
  · exact ⟨zero.1,fun _ => zero.2⟩
  · next diff =>
    rcases slot with actual | ⟨_,empty⟩
    · exact actual
    · exact (diff (by rw [empty,zero.2])).elim

open OracleAddress HashDependencies
open ExpansionMasks (GoodTable scheme)
open DecodedProjection (DecodeTile Trace)

abbrev Inputs (W : Type) := Basis Address Digest W Calls
def firstSlot : Fin Calls := ⟨0,by unfold Calls; positivity⟩

/-- Slot zero is always the initialization frame. -/
def selected (keep : Fin Calls → W → Bool) (i : Fin Calls) (w : W) : Bool := i.val == 0 || keep i w

variable (keep : Fin Calls → W → Bool) (work : W) (gates : ℕ → Gate Address Digest W Calls)

private theorem certified {q : ℕ} (take : Fin q → W → Bool) (start : X)
    (work : W) (gs : ℕ → Gate X Digest W q)
    (pos : 0 < q) (first : ∀ w, take ⟨0,pos⟩ w = true) :
    Authentic (program take start work gs) q (saved pos) ∧
    ∀ h a, ((program take start work gs).runAt addStep h q).ofLp a ≠ 0 →
      (saved pos ⟨0,pos⟩ a).1 = start := by
  have inv := recorded take start work gs pos first
  exact ⟨fun h a hit j => (inv h a hit j).1,fun h a hit => (inv h a hit ⟨0,pos⟩).2 rfl⟩

open Classical in
/-- The probability statement for this oracle program only needs the
correspondence between a successful output and a false decoded trace. -/
theorem conditional (win : Inputs W → Prop)
    (src : IndexedParser.SourceId) (f : DecodeTile)
    (interpret : ∀ t, GoodTable codec t → ∀ h a,
      ((program (selected keep) OracleAddress.initial work gates).runAt addStep
        (Expose.patch (ExpansionMasks.exposed codec) t h) Calls).ofLp a ≠ 0 →
      win a → ¬ Expose.collision (saved firstSlot.isLt) a →
      ¬ (scheme codec t).Collides (retained (saved firstSlot.isLt) firstSlot a) →
      Trace t src f (retained (saved firstSlot.isLt) firstSlot a)) :
    (𝔼 h : Address → Digest,
      Expose.chance (program (selected keep) OracleAddress.initial work gates) win h) < 1 / 2^179 := by
  have cert := certified (selected keep) OracleAddress.initial work gates firstSlot.isLt (fun _ => rfl)
  exact DecodedProjection.conditional (program (selected keep) OracleAddress.initial work gates)
    (saved firstSlot.isLt) firstSlot win src f
    (normalized (selected keep) OracleAddress.initial work gates).le cert.1 cert.2 interpret

end
end LoggedOracle
