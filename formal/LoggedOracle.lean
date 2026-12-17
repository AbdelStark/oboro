import DecodedProjection

/-! A coherent fixed-budget oracle program with a protected record of selected calls. -/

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

omit [Fintype X] [Fintype Y] [Fintype W] [AddCommGroup Y] in
private theorem involution (i : Fin q) (both : Bool) :
    Function.Involutive (exchange (X := X) (Y := Y) (W := W) i both) := by
  rintro ⟨x,y,w,t⟩
  cases both <;> simp [exchange]

variable (save : Fin q → Bool) (start : X) (initialWork : W)
    (g : ℕ → Gate X Y W q)

private def move (n : ℕ) (both : Bool) : Basis X Y W q ≃ Basis X Y W q :=
  if h : n < q then
    if save ⟨n,h⟩ then
      ⟨exchange ⟨n,h⟩ both, exchange ⟨n,h⟩ both, involution _ _, involution _ _⟩
    else Equiv.refl _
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
      (if h : n < q then if save ⟨n,h⟩ then exchange ⟨n,h⟩ both a else a else a) := by
  change ψ.ofLp ((move save n both).symm a) = _
  unfold move
  by_cases h : n < q
  · rw [dite_eq_left h, dite_eq_left h]
    by_cases keep : save ⟨n,h⟩ = true
    · rw [ite_eq_left keep, ite_eq_left keep]
      rfl
    · rw [ite_eq_right keep, ite_eq_right keep]
      rfl
  · rw [dite_eq_right h, dite_eq_right h]
    rfl

private theorem update_amplitude (h : X → Y) (i : Fin q) (ψ : State X Y W q)
    (x : X) (y : Y) (w : W) (t : Tape X Y q) :
    (perm save i.val true (valueOracle addStep h (perm save i.val false ψ))).ofLp
      (x,y,w,t) = if save i then ψ.ofLp ((t i).1,y,w,
        Function.update t i (x,(t i).2 - h (t i).1)) else ψ.ofLp (x,y-h x,w,t) := by
  cases hs : save i <;>
    simp [perm_apply, hs, exchange, valueOracle_apply, addStep_apply]

private def Invariant (h : X → Y) (n : ℕ) (a : Basis X Y W q) : Prop :=
  (n = 0 → a.1 = start) ∧ ∀ i : Fin q,
    let pair := a.2.2.2 i
    if i.val < n ∧ save i then
      h pair.1 = pair.2 ∧ (i.val = 0 → pair.1 = start)
    else pair = (start,0)

private theorem seed_hit (a : Basis X Y W q)
    (hit : (seed start initialWork).ofLp a ≠ 0) : a = initial start initialWork := by
  classical
  by_contra bad
  exact hit (by simp [seed, EuclideanSpace.single, bad])

private theorem valid (h : X → Y) (n : ℕ) (bound : n ≤ q) (a : Basis X Y W q)
    (hit : (raw save start initialWork g h n).ofLp a ≠ 0) : Invariant save start h n a := by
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
    by_cases keep : save i = true
    · rw [ite_eq_left keep] at active
      obtain ⟨first,prior⟩ := ih (by omega) _ active
      by_cases same : j = i
      · subst j
        have blank := prior i
        simp [i] at blank
        simp only [i, Nat.lt_succ_self, true_and, show save ⟨n,bound⟩ = true from keep,
          ↓reduceIte]
        exact ⟨(sub_eq_zero.mp blank.2).symm,first⟩
      · have diff : j.val ≠ n := fun he => same (Fin.ext he)
        have earlier : j.val < n ↔ j.val < n + 1 := by omega
        simpa only [Function.update_of_ne same, earlier] using prior j
    · rw [ite_eq_right keep] at active
      have prior := (ih (by omega) _ active).2 j
      by_cases same : j = i
      · subst j
        simpa [keep] using prior
      · have diff : j.val ≠ n := fun he => same (Fin.ext he)
        have earlier : j.val < n ↔ j.val < n + 1 := by omega
        simpa only [earlier] using prior

variable (pos : 0 < q)

/-- Reuse the initial answer for unused slots. -/
def saved (j : Fin q) (a : Basis X Y W q) : X × Y :=
  a.2.2.2 (if save j then j else ⟨0,pos⟩)

theorem normalized : ‖(program save start initialWork g).init‖ = 1 := by
  classical
  simp only [program, seed, EuclideanSpace.single, PiLp.norm_single, norm_one]

theorem recorded (first : save ⟨0,pos⟩ = true) (h : X → Y) (a : Basis X Y W q)
    (hit : ((program save start initialWork g).runAt addStep h q).ofLp a ≠ 0)
    (j : Fin q) : h (saved save pos j a).1 = (saved save pos j a).2 ∧
      (j.val = 0 → (saved save pos j a).1 = start) := by
  rw [run, perm_apply, dite_eq_right (lt_irrefl q)] at hit
  have inv := (valid save start initialWork g h q le_rfl a hit).2
  by_cases keep : save j = true
  · simpa [saved, keep] using inv j
  · have other : j.val ≠ 0 := fun he => keep ((congrArg save (Fin.ext he)).trans first)
    have one := inv ⟨0,pos⟩
    simp [first,pos] at one
    simpa [saved, keep, other] using one.1

open OracleAddress HashDependencies
open ExpansionMasks (GoodTable scheme)
open DecodedProjection (DecodeTile Trace)

abbrev Inputs (W : Type) := Basis Address Digest W Calls
def firstSlot : Fin Calls := ⟨0,by unfold Calls; positivity⟩

/-- Slot zero is always the initialization frame. -/
def selected (keep : Fin Calls → Bool) (i : Fin Calls) : Bool := i.val == 0 || keep i

variable (keep : Fin Calls → Bool) (work : W) (gates : ℕ → Gate Address Digest W Calls)

private theorem certified {q : ℕ} (take : Fin q → Bool) (start : X)
    (work : W) (gs : ℕ → Gate X Digest W q)
    (pos : 0 < q) (first : take ⟨0,pos⟩ = true) :
    Authentic (program take start work gs) q (saved take pos) ∧
    ∀ h a, ((program take start work gs).runAt addStep h q).ofLp a ≠ 0 →
      (saved take pos ⟨0,pos⟩ a).1 = start := by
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
      win a → ¬ Expose.collision (saved (selected keep) firstSlot.isLt) a →
      ¬ (scheme codec t).Collides (retained (saved (selected keep) firstSlot.isLt) firstSlot a) →
      Trace t src f (retained (saved (selected keep) firstSlot.isLt) firstSlot a)) :
    (𝔼 h : Address → Digest,
      Expose.chance (program (selected keep) OracleAddress.initial work gates) win h) < 1 / 2^179 := by
  have cert := certified (selected keep) OracleAddress.initial work gates firstSlot.isLt rfl
  exact DecodedProjection.conditional (program (selected keep) OracleAddress.initial work gates)
    (saved (selected keep) firstSlot.isLt) firstSlot win src f
    (normalized (selected keep) OracleAddress.initial work gates).le cert.1 cert.2 interpret

end
end LoggedOracle
