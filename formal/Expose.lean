import RecordedOracle

/-! Mask a fixed subset of QROM addresses by a free function table.
The effective oracle still takes just one ordinary call. -/

open Finset Cslib Cslib.Quantum Cslib.Crypto.QROM
open scoped BigOperators
namespace Expose
noncomputable section

variable {X Y W U : Type} [Fintype X] [Fintype Y] [Fintype W] [Fintype U]
  [AddCommGroup Y]


private def w (Y : Type) [Fintype Y] : ℂ := (Real.sqrt (Fintype.card Y) : ℂ)⁻¹

private def spread (Y : Type) [Fintype Y] (ψ : EuclideanSpace ℂ U) :
    EuclideanSpace ℂ (U × Y) :=
  WithLp.toLp 2 fun a => w Y * ψ.ofLp a.1

private theorem w_sq :
    (Fintype.card Y : ℝ) * ‖w Y‖ ^ 2 = 1 := by
  have hc : (0 : ℝ) < Fintype.card Y := by exact_mod_cast Fintype.card_pos
  rw [w, norm_inv, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (Real.sqrt_nonneg _),
    inv_pow, Real.sq_sqrt hc.le, mul_inv_cancel₀ hc.ne']

omit [Fintype U] in
private theorem sum_spread (ψ : EuclideanSpace ℂ U) (x : U) :
    ∑ y : Y, ‖(spread Y ψ).ofLp (x,y)‖ ^ 2 = ‖ψ.ofLp x‖ ^ 2 := by
  change (∑ _y : Y, ‖w Y * ψ.ofLp x‖ ^ 2) = _
  rw [sum_const, nsmul_eq_mul, card_univ, norm_mul, mul_pow, ← mul_assoc, w_sq, one_mul]

private theorem norm_spread (ψ : EuclideanSpace ℂ U) : ‖spread Y ψ‖ = ‖ψ‖ := by
  apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  rw [EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq, Fintype.sum_prod_type]
  exact sum_congr rfl fun x _ => sum_spread ψ x

omit [AddCommGroup Y] in
private theorem spread_lift (T : EuclideanSpace ℂ U →ₗᵢ[ℂ] EuclideanSpace ℂ U)
    (ψ : EuclideanSpace ℂ U) : liftLeftIso T (spread Y ψ) = spread Y (T ψ) := by
  ext ⟨x,y⟩
  rw [liftLeftIso_apply]
  change (T (w Y • ψ)).ofLp x = _
  rw [map_smul]
  rfl

variable (p : X → Prop) [DecidablePred p]

/-- At each exposed address exchange the response register with a uniform auxiliary. -/
private def swap : ((X × Y × W) × Y) ≃ X × Y × W × Y where
  toFun := fun ((x,y,a),b) => if p x then (x,b,a,y) else (x,y,a,b)
  invFun := fun (x,y,a,b) => if p x then ((x,b,a),y) else ((x,y,a),b)
  left_inv := by rintro ⟨⟨x,y,a⟩,b⟩; by_cases h : p x <;> simp [h]
  right_inv := by rintro ⟨x,y,a,b⟩; by_cases h : p x <;> simp [h]

private def perm : EuclideanSpace ℂ ((X × Y × W) × Y) ≃ₗᵢ[ℂ] ValueState X Y (W × Y) :=
  LinearIsometryEquiv.piLpCongrLeft 2 ℂ ℂ (swap p)

def read (z : X × Y × W × Y) : X × Y × W := ((swap p).symm z).1

def prepare (ψ : ValueState X Y W) : ValueState X Y (W × Y) := perm p (spread Y ψ)

theorem prepare_norm (ψ : ValueState X Y W) : ‖prepare p ψ‖ = ‖ψ‖ := by
  rw [prepare, LinearIsometryEquiv.norm_map, norm_spread]

omit [AddCommGroup Y] in
private theorem prepare_apply (ψ : ValueState X Y W) (a : X × Y × W × Y) :
    (prepare p ψ).ofLp a = w Y * ψ.ofLp (read p a) := rfl

/-- Replace only the exposed portion of h by the fixed table k. -/
def patch (k h : X → Y) : X → Y := fun x => if p x then k x else h x

private theorem hidden (h : X → Y) (ψ : ValueState X Y W) :
    valueOracle addStep h (prepare p ψ) =
    prepare p (valueOracle addStep (patch p 0 h) ψ) := by
  ext ⟨x,y,a,b⟩
  rw [valueOracle_apply, addStep_apply, prepare_apply]
  by_cases hx : p x <;>
    simp [read, swap, hx, patch, prepare_apply, valueOracle_apply, addStep_apply]

private theorem join (k h : X → Y) (ψ : ValueState X Y W) :
    valueOracle addStep (patch p k 0) (valueOracle addStep (patch p 0 h) ψ) =
    valueOracle addStep (patch p k h) ψ := by
  ext ⟨x,y,a⟩
  by_cases hx : p x <;> simp [hx, patch, valueOracle_apply, addStep_apply]

variable (k : X → Y) (A : QuantumOracleAlg X Y W)

private def inFrame (T : ValueState X Y W →ₗᵢ[ℂ] ValueState X Y W) :
    ValueState X Y (W × Y) →ₗᵢ[ℂ] ValueState X Y (W × Y) :=
  (perm p).toLinearIsometry.comp ((liftLeftIso T).comp (perm p).symm.toLinearIsometry)

omit [AddCommGroup Y] in
private theorem act (T : ValueState X Y W →ₗᵢ[ℂ] ValueState X Y W)
    (ψ : ValueState X Y W) : inFrame p T (prepare p ψ) = prepare p (T ψ) := by
  change perm p (liftLeftIso T ((perm p).symm (perm p (spread Y ψ)))) = _
  rw [LinearIsometryEquiv.symm_apply_apply, spread_lift]
  rfl

def simulate : QuantumOracleAlg X Y (W × Y) where
  queries := A.queries
  init := prepare p A.init
  unitary
    | 0 => inFrame p (A.unitary 0)
    | n+1 => inFrame p ((A.unitary (n+1)).comp
        (valueOracle addStep (patch p k 0)).toLinearIsometry)

theorem run (h : X → Y) (n : ℕ) :
    (simulate p k A).runAt addStep h n = prepare p (A.runAt addStep (patch p k h) n) := by
  induction n with
  | zero =>
    simp only [QuantumOracleAlg.runAt, runValue, simulate, act]
  | succ n ih =>
    unfold QuantumOracleAlg.runAt at *
    simp only [runValue, ih, hidden]
    simp only [simulate, act]
    exact congrArg (fun ψ => prepare p (A.unitary (n+1) ψ))
      (join p k h (runValue addStep A.unitary A.init (patch p k h) n))

open Classical in
theorem distribution (ψ : ValueState X Y W) (event : X × Y × W → Prop) :
    measureProb (prepare p ψ) (univ.filter fun a => event (read p a)) =
    measureProb ψ (univ.filter event) := by
  rw [measureProb, measureProb, sum_filter, sum_filter, ← Equiv.sum_comp (swap p),
    Fintype.sum_prod_type]
  refine sum_congr rfl fun x _ => ?_
  simp only [prepare_apply, read, Equiv.symm_apply_apply]
  by_cases hx : event x
  · simp only [hx, ite_true]
    exact sum_spread ψ x
  · simp [hx]

open Classical in
theorem law (h : X → Y) (n : ℕ) (event : X × Y × W → Prop) :
    measureProb ((simulate p k A).runAt addStep h n) (univ.filter fun a => event (read p a)) =
    measureProb (A.runAt addStep (patch p k h) n) (univ.filter event) := by
  rw [run, distribution]

omit [Fintype X] [Fintype Y] [AddCommGroup Y] in
private theorem roundtrip (t : (X → Y) × (X → Y)) :
    (patch p (patch p t.1 t.2) (patch p t.2 t.1),
     patch p (patch p t.2 t.1) (patch p t.1 t.2)) = t := by
  ext x <;> by_cases hp : p x <;> simp [patch, hp]

/-- Patching an independent random table gives the original marginal
without conditioning the remaining oracle on collision freedom. -/
theorem marginal [DecidableEq X] (f : (X → Y) → ℝ) :
    (𝔼 k : X → Y, 𝔼 h : X → Y, f (patch p k h)) = 𝔼 h : X → Y, f h := by
  let e : ((X → Y) × (X → Y)) ≃ ((X → Y) × (X → Y)) :=
    ⟨fun (a,b) => (patch p a b, patch p b a), fun (a,b) => (patch p a b, patch p b a),
     roundtrip p, roundtrip p⟩
  have eq := Fintype.expect_equiv e (fun t => f (patch p t.1 t.2))
    (fun t => f t.1) (by intro; rfl)
  rw [Fintype.expect_prod_type, Fintype.expect_prod_type] at eq
  simpa only [Fintype.expect_const] using eq

open HashDependencies

variable {m q : ℕ} (log : Fin m → (X × Y × W) → Record X Y)

def trimmed (j : Fin m) (i : Fin m) (a : X × Y × W) : Record X Y :=
  if p (log i a).1 then log j a else log i a

/-- Each exposed call is replaced by a repeat of an ordinary retained call.
No authenticity of the exposed answer under the hidden oracle is required. -/
theorem trim_auth (j : Fin m) (auth : Authentic A q log)
    (ordinary : ∀ h a, (A.runAt addStep h q).ofLp a ≠ 0 → ¬ p (log j a).1) :
    Authentic (simulate p k A) q (fun i z => trimmed p log j i (read p z)) := by
  intro h z hz i
  rw [run, prepare_apply] at hz
  have ha := right_ne_zero_of_mul hz
  have he (l : Fin m) (hl : ¬ p (log l (read p z)).1) :
      h (log l (read p z)).1 = (log l (read p z)).2 := by
    simpa only [patch, ite_eq_right hl] using auth _ _ ha l
  dsimp only [trimmed]
  split
  · exact he j (ordinary _ _ ha)
  · exact he i (by assumption)

open Classical in
private theorem ignore_missing (ψ : EuclideanSpace ℂ U) (s t : U → Prop)
    (eq : ∀ x, ψ.ofLp x ≠ 0 → (s x ↔ t x)) :
    measureProb ψ (univ.filter s) = measureProb ψ (univ.filter t) := by
  rw [measureProb, measureProb, sum_filter, sum_filter]
  refine sum_congr rfl fun x _ => ?_
  by_cases h : ψ.ofLp x = 0
  · simp [h]
  · simp [eq x h]

def collision (a : X × Y × W) : Prop :=
  ∃ i j, (log i a).1 ≠ (log j a).1 ∧ (log i a).2 = (log j a).2

open Classical in
private theorem split_event (ψ : EuclideanSpace ℂ U) (s bad : U → Prop) :
    measureProb ψ (univ.filter s) ≤ measureProb ψ (univ.filter bad) +
      measureProb ψ (univ.filter fun a => s a ∧ ¬ bad a) := by
  have incl : univ.filter s ⊆ univ.filter bad ∪ univ.filter (fun a => s a ∧ ¬ bad a) := by
    intro x h
    simp only [mem_union, mem_filter, mem_univ, true_and] at *
    exact or_iff_not_imp_left.mpr fun no => ⟨h,no⟩
  exact (measureProb_mono ψ incl).trans (sum_union_le_of_nonneg fun _ _ => sq_nonneg _)

open CheckpointCovers
set_option exponentiation.threshold 512
set_option maxRecDepth 4096

abbrev Log (X W : Type) := Fin Calls → X × Digest × W → Record X Digest
abbrev Trial (X W : Type) [Fintype X] [Fintype W] := QuantumOracleAlg X Digest W

/-- An interpretation for one choice of exposed tables. The recursive
invariant is needed only for a parsed state in an unmarked database. -/
structure Rule (X : Type) [Fintype X] [DecidableEq X] where
  layout : Layout X Digest
  parse : Parser layout
  pointers : ∀ a, (layout.inputs a).length ≤ 2 ^ 16
  fibers : ∀ x v, (layout.fiber x v).length ≤ 1024 * 189 ^ 2
  prefixes : ∀ (D : OracleDB X Digest) (x : X), D x = none →
    ¬ layout.Bad (HashDependencies.mark layout (program parse)) (entries D) →
    ∀ i r, Runs layout (slice layout (entries D) x) (parse i x) r →
      Replay parse (entries D) (r.pre (entries D))

variable [DecidableEq X]
variable (B : Trial X W) (saved : Log X W) (j : Fin Calls) (win : X × Digest × W → Prop)

open Classical in
def chance (f : X × Digest × W → Prop) (h : X → Digest) : ℝ :=
  measureProb (B.runAt addStep h Calls) (univ.filter f)

def Replays (t : X → Digest) : Prop :=
  ∃ R : Rule X, ∀ h a, (B.runAt addStep (patch p t h) Calls).ofLp a ≠ 0 →
    win a → ¬ collision saved a →
      let d := List.ofFn fun i => trimmed p saved j i a
      R.layout.Collides d ∨ Replay R.parse d False

open Classical in
private theorem conditional (init : ‖B.init‖ ≤ 1) (auth : Authentic B Calls saved)
    (ordinary : ∀ h a, (B.runAt addStep h Calls).ofLp a ≠ 0 → ¬ p (saved j a).1)
    (t : X → Digest) (rule : Replays p B saved j win t) :
    (𝔼 h : X → Digest, chance B (fun a => win a ∧ ¬ collision saved a) (patch p t h))
      + 1 / 2^204 + 1 / 2^415 < 1 / 2^179 := by
  obtain ⟨R, valid⟩ := rule
  let event (a : X × Digest × W) := win a ∧ ¬ collision saved a
  let possible (a : X × Digest × W) := ∃ h, (B.runAt addStep (patch p t h) Calls).ofLp a ≠ 0
  let survive := fun a => event a ∧ possible a
  have hn : ‖(simulate p t B).init‖ ≤ 1 := by
    change ‖prepare p B.init‖ ≤ 1
    rwa [prepare_norm]
  have estimate := reachable512 R.layout R.parse (simulate p t B) hn _
    (trim_auth p t B saved j auth ordinary) (fun z => survive (read p z)) (by
      rintro z ⟨⟨hs,hc⟩,h,hz⟩
      exact valid h _ hz hs hc) R.pointers R.fibers R.prefixes
  have eq (h : X → Digest) : chance B event (patch p t h) = chance B survive (patch p t h) := by
    unfold chance
    apply ignore_missing
    intro a ha
    exact ⟨fun he => ⟨he,h,ha⟩, fun he => he.1⟩
  have eq' := expect_congr (s := univ) rfl
    (fun h _ => (eq h).trans (law p t B h Calls survive).symm)
  change (𝔼 h : X → Digest, chance B event (patch p t h)) + _ + _ < _
  rw [eq']
  exact estimate

open Classical in
def failure (good : (X → Digest) → Prop) (t : X → Digest) : ℝ :=
  if good t then 0 else 1

open Classical in
/-- One game bound. First charge collisions in the original oracle. Then
average the noncollision event with fresh independent index tables.
The laws of the query algorithm are unchanged even for coherent queries. -/
theorem joint512 (init : ‖B.init‖ ≤ 1) (auth : Authentic B Calls saved)
    (ordinary : ∀ h a, (B.runAt addStep h Calls).ofLp a ≠ 0 → ¬ p (saved j a).1)
    (good : (X → Digest) → Prop)
    (exceptional : (𝔼 t : X → Digest, failure good t) ≤ 1 / 2^415)
    (interpret : ∀ t, good t → Replays p B saved j win t) :
    (𝔼 h : X → Digest, chance B win h) < 1 / 2^179 := by
  let rest := fun a => win a ∧ ¬ collision saved a
  let budget : ℝ := 1 / 2^179 - 1 / 2^415 - 1 / 2^204
  have coll : (𝔼 h, chance B (collision saved) h) < 1 / 2^204 :=
    collision512 B init saved auth (collision saved) (fun _ h => h)
  have pay (t : X → Digest) :
      (𝔼 h, chance B rest (patch p t h)) ≤ budget + failure good t := by
    by_cases ht : good t
    · have h := conditional p B saved j win init auth ordinary t (interpret t ht)
      rw [failure, ite_eq_left ht, add_zero]
      exact (lt_sub_iff_add_lt.mpr (lt_sub_iff_add_lt.mpr h)).le
    · rw [failure, ite_eq_right ht]
      apply expect_le univ_nonempty
      intro h _
      have hcap : chance B rest (patch p t h) ≤ 1 := by
        unfold chance
        apply le_trans (measureProb_mono _ (subset_univ _))
        rw [measureProb_univ, QuantumOracleAlg.norm_runAt]
        exact pow_le_one₀ (norm_nonneg _) init
      exact hcap.trans (by unfold budget; norm_num)
  have left := expect_le_expect (s := univ) (fun t _ => pay t)
  rw [marginal p (chance B rest), expect_add_distrib, Fintype.expect_const] at left
  have both (h : X → Digest) :
      chance B win h ≤ chance B (collision saved) h + chance B rest h := by
    unfold chance
    convert split_event (B.runAt addStep h Calls) win (collision saved) using 3
    congr 1
  have total := expect_le_expect (s := univ) (fun h _ => both h)
  rw [expect_add_distrib] at total
  refine total.trans_lt ((add_lt_add_of_lt_of_le coll
    (left.trans (add_le_add_right exceptional budget))).trans_le ?_)
  unfold budget
  norm_num

end
end Expose

#print axioms Expose.joint512
