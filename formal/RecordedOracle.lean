import Reachable
import CslibFrontier.Crypto.Quantum.QROM.CompressedOracle
import CslibFrontier.Foundations.Data.Finset.SumSubadd
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
A database insertion bound for a list of linked records suffices for
Cslib's quantum query theorem. An algorithm may keep classical records
of setup and verification in its work register. No assumption is made
about the answers or even the support of the other queries.

Uses cslib-frontier 7c25159ebb6c524deab1ccb0128ec99b9b4c1baf.
-/

open Finset Cslib Cslib.Quantum Cslib.Crypto.QROM
open scoped BigOperators
namespace HashDependencies

variable {X Y W : Type} [Fintype X] [AddCommGroup Y]

noncomputable def entries (D : OracleDB X Y) : List (Record X Y) :=
  (dbSupport D).toList.map fun x => (x, (D x).getD 0)

private theorem mem_entries {D : OracleDB X Y} {a : Record X Y} :
    a ∈ entries D ↔ D a.1 = some a.2 := by
  rcases a with ⟨x, y⟩
  simp only [entries, List.mem_map, Finset.mem_toList, dbSupport, mem_filter, mem_univ,
    true_and, Prod.mk.injEq]
  cases h : D x <;> simp [h]

variable [DecidableEq X] [DecidableEq Y]
variable (s : Layout X Y) (mark : List (Record X Y) → X → Y → Prop)

/-- Count the values forbidden by one unassigned address. -/
def choices (B L K t : ℕ) := t * (1 + L) + (t + 1) * (B + L) + K

/-- All supporting subgraphs of the same unmarked database must share
one list of exceptions at the final address. -/
def Rare (K : ℕ) :=
  ∀ (D : OracleDB X Y) (x : X), D x = none → ¬ s.Bad mark (entries D) →
    ∃ ys : List Y, ys.length ≤ K ∧ ∀ y, s.Possible mark (entries D) x y → y ∈ ys

theorem stable {B L K : ℕ} (pointers : ∀ a, (s.inputs a).length ≤ B)
    (fibers : ∀ x v, (s.fiber x v).length ≤ L) (rare : Rare s mark K)
    (t : ℕ) (x : X) (D : OracleDB X Y) (size : (dbSupport D).card ≤ t) :
    ∃ F : Finset Y, (F.card : ℝ) ≤ (choices B L K t : ℝ) ∧
       ((∀ d : Option Y, (∀ y ∈ F, d ≠ some y) →
         ¬ s.Bad mark (entries (Function.update D x d))) ∨
        (∀ d : Option Y, (∀ y ∈ F, d ≠ some y) →
         s.Bad mark (entries (Function.update D x d)))) := by
  let E := Function.update D x none
  have empty : E x = none := Function.update_self _ _ _
  have sub (d : Option Y) : entries E ⊆ entries (Function.update D x d) := by
    intro a ha
    rw [mem_entries] at ha ⊢
    by_cases h : a.1 = x
    · simp [h, empty] at ha
    · simpa only [E, Function.update_of_ne h] using ha
  by_cases bad : s.Bad mark (entries E)
  · exact ⟨∅, by simp, .inr fun d _ => persistent s mark (sub d) bad⟩
  obtain ⟨ys, hk, cover⟩ := rare E x empty bad
  obtain ⟨exc, bound, covers⟩ :=
    transition s mark (entries E) x B L pointers (fibers x) bad ys cover
  have n : (entries E).length ≤ t := by
    simp only [entries, List.length_map, length_toList]
    refine le_trans (card_le_card ?_) size
    intro a ha
    simp only [dbSupport, mem_filter, mem_univ, true_and] at ha ⊢
    by_cases h : a = x
    · simp [h, empty] at ha
    · simpa only [E, Function.update_of_ne h] using ha
  refine ⟨exc.toFinset, ?_, .inl ?_⟩
  · have card : exc.toFinset.card ≤ choices B L K t :=
      le_trans (List.toFinset_card_le _) (le_trans bound
        (Nat.add_le_add (Nat.add_le_add (Nat.mul_le_mul_right _ n)
          (Nat.mul_le_mul_right _ (Nat.succ_le_succ n))) hk))
    exact_mod_cast card
  · rintro (_|y) avoid new
    · exact bad new
    · apply avoid y _ rfl
      refine List.mem_toFinset.mpr (covers y (persistent s mark ?_ new))
      intro a ha
      rw [mem_entries] at ha
      by_cases h : a.1 = x
      · rw [h, Function.update_self, Option.some.injEq] at ha
        exact List.mem_cons.mpr (.inl (Prod.ext h ha.symm))
      · apply List.mem_cons.mpr
        exact .inr (mem_entries.mpr (by simpa only [E, Function.update_of_ne h] using ha))

variable [Fintype Y] [Fintype W]

open Classical in
private theorem database_mass (R : QromRange Y) (A : QuantumOracleAlg X Y W)
    (init : ‖A.init‖ ≤ 1) (q : ℕ)
    {B L K : ℕ} (pointers : ∀ a, (s.inputs a).length ≤ B)
    (fibers : ∀ x v, (s.fiber x v).length ≤ L) (rare : Rare s mark K) :
    measureProb (compJointRun A q)
        (univ.filter fun p => s.Bad mark (entries p.2)) ≤
      q ^ 2 * (6 * choices B L K q / (Fintype.card Y : ℝ)) := by
  let budget (t : ℕ) := (choices B L K t : ℝ)
  let c := Real.sqrt (6 * budget q / Fintype.card Y)
  have noMark : ¬ s.Bad mark (entries (fun _ => none)) := by
    simp [entries, Layout.Bad, Layout.Collides, dbSupport_empty]
  have h := norm_projDB_compJointRun_le R (fun D => s.Bad mark (entries D)) noMark
    budget (stable s mark pointers fibers rare) A q
  have monotone : Monotone budget := by
    intro i j ij
    have le : choices B L K i ≤ choices B L K j :=
      Nat.add_le_add (Nat.add_le_add (Nat.mul_le_mul_right _ ij)
        (Nat.mul_le_mul_right _ (Nat.succ_le_succ ij))) le_rfl
    unfold budget
    exact_mod_cast le
  have step : ∑ t ∈ range q, Real.sqrt (6 * budget t / Fintype.card Y) ≤ q * c := by
    convert sum_le_sum (s := range q)
      (g := fun _ => c) (f := fun t => Real.sqrt (6 * budget t / Fintype.card Y))
      (fun t ht => Real.sqrt_le_sqrt (div_le_div_of_nonneg_right
        (mul_le_mul_of_nonneg_left (monotone (mem_range.mp ht).le) (by norm_num))
        (by positivity))) using 1
    simp
  have cap := h.trans (mul_le_of_le_one_right (by positivity) init)
  have sq := pow_le_pow_left₀ (norm_nonneg _) (cap.trans step) 2
  rw [projDB, norm_projOutcomes_sq, mul_pow, show c ^ 2 =
    6 * budget q / Fintype.card Y from Real.sq_sqrt (by unfold budget; positivity)] at sq
  exact sq

/-- The classical log may repeat an address for padding. All its
records must match the real oracle on the support of the computation. -/
def Authentic (A : QuantumOracleAlg X Y W) (q : ℕ) {m : ℕ}
    (log : Fin m → (X × Y × W) → Record X Y) :=
  ∀ (H : X → Y) (a : X × Y × W), (A.runAt addStep H q).ofLp a ≠ 0 →
    ∀ j, H (log j a).1 = (log j a).2

open Classical in
private theorem record_error (A : QuantumOracleAlg X Y W) (q : ℕ)
    (init : ‖A.init‖ ≤ 1) {m : ℕ} (log : Fin m → (X × Y × W) → Record X Y)
    (auth : Authentic A q log) (j : Fin m) :
    measureProb (compJointRun A q)
        (univ.filter fun p => p.2 (log j p.1).1 ≠ some (log j p.1).2) ≤
      2 / (Fintype.card Y : ℝ) := by
  have h := norm_mismatch_decompAll_le (fun a => (log j a).1) (fun a => (log j a).2)
    (stdJointRun A q) (by
      intro a D miss
      rw [stdJointRun_apply_eq]
      split
      · rename_i all
        let H := fun x => (D x).get (all x)
        have vanish : (A.runAt addStep H q).ofLp a = 0 := by
          by_contra active
          apply miss
          rw [← auth H a active j]
          exact (Option.some_get _).symm
        exact mul_eq_zero_of_right _ vanish
      · rfl)
  rw [stdJointRun_eq_decompAll_compJointRun, decompAll_involutive, decompAll.norm_map,
    norm_compJointRun] at h
  have sq := pow_le_pow_left₀ (norm_nonneg _)
    (h.trans (mul_le_of_le_one_right (Real.sqrt_nonneg _) init)) 2
  rw [norm_projOutcomes_sq, Real.sq_sqrt (by positivity)] at sq
  exact sq

open Classical in
/-- Single finite additive oracle, q calls including all logged setup
and replay. The success predicate is a property of the final work
registers. This does not construct an Oboro reduction. -/
theorem recorded_bound (R : QromRange Y) (A : QuantumOracleAlg X Y W) (q : ℕ)
    (init : ‖A.init‖ ≤ 1) {m : ℕ} (log : Fin m → (X × Y × W) → Record X Y)
    (auth : Authentic A q log) (success : X × Y × W → Prop)
    (cert : ∀ a, success a → s.Bad mark (List.ofFn fun j => log j a))
    {B L K : ℕ} (pointers : ∀ a, (s.inputs a).length ≤ B)
    (fibers : ∀ x v, (s.fiber x v).length ≤ L) (rare : Rare s mark K) :
    (𝔼 H : X → Y, measureProb (A.runAt addStep H q) (univ.filter success)) ≤
      q ^ 2 * (6 * choices B L K q / (Fintype.card Y : ℝ)) + 2 * m / Fintype.card Y := by
  rw [← measureProb_compJointRun_adv_eq_expect]
  let win := univ.filter fun p : (X × Y × W) × OracleDB X Y => success p.1
  let db := univ.filter fun p : (X × Y × W) × OracleDB X Y => s.Bad mark (entries p.2)
  let miss (j : Fin m) := univ.filter fun p : (X × Y × W) × OracleDB X Y =>
    p.2 (log j p.1).1 ≠ some (log j p.1).2
  have cover : win ⊆ db ∪ univ.biUnion miss := by
    rintro ⟨a, D⟩ hwin
    apply mem_union.mpr
    by_cases h : ∀ j, D (log j a).1 = some (log j a).2
    · left
      apply mem_filter.mpr
      refine ⟨mem_univ _, persistent s mark ?_ (cert a (mem_filter.mp hwin).2)⟩
      intro b hb
      obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hb
      exact mem_entries.mpr (h j)
    · obtain ⟨j, hj⟩ := not_forall.mp h
      exact .inr (mem_biUnion.mpr ⟨j, mem_univ _, mem_filter.mpr ⟨mem_univ _, hj⟩⟩)
  have misses : measureProb (compJointRun A q) (univ.biUnion miss) ≤
      2 * m / (Fintype.card Y : ℝ) := by
    refine le_trans (sum_biUnion_le_of_nonneg univ miss (fun _ _ => sq_nonneg _)) ?_
    have h := sum_le_sum (s := univ) (fun j _ => record_error A q init log auth j)
    simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at h
    exact h.trans_eq (by ring)
  exact le_trans (measureProb_mono _ cover)
    ((sum_union_le_of_nonneg (fun _ _ => sq_nonneg _)).trans
      (add_le_add (database_mass s mark R A init q pointers fibers rare) misses))

set_option exponentiation.threshold 512
abbrev Digest := BitString 512
abbrev Calls : ℕ := 2 ^ 101

open Classical in
/-- The probability budget conditional on the public prefix and last-answer
hypotheses. This leaves room for raw collisions and exceptional tables. -/
theorem conditional512 (layout : Layout X Digest)
    (test : List (Record X Digest) → X → Digest → Prop)
    (A : QuantumOracleAlg X Digest W) (init : ‖A.init‖ ≤ 1)
    (log : Fin Calls → (X × Digest × W) → Record X Digest)
    (auth : Authentic A Calls log) (success : X × Digest × W → Prop)
    (cert : ∀ a, success a → layout.Bad test (List.ofFn fun j => log j a))
    (pointers : ∀ a, (layout.inputs a).length ≤ 2 ^ 16)
    (fibers : ∀ x v, (layout.fiber x v).length ≤ 1024 * 189 ^ 2)
    (cover : ∀ (D : OracleDB X Digest) (x : X), D x = none → ¬ layout.Bad test (entries D) →
      FieldPrefix.Cover (layout.Possible test (entries D) x)) :
    (𝔼 H : X → Digest, measureProb (A.runAt addStep H Calls) (univ.filter success))
      + 1 / 2 ^ 204 + 1 / 2 ^ 415 < 1 / 2 ^ 179 := by
  have rare : Rare layout test (336 * (87382 * 2 ^ 32 + 2 ^ 118)) :=
    fun d x hx good => FieldPrefix.last_answers (cover d x hx good)
  have cap := recorded_bound layout test (bitStringQromRange 512) A Calls init
    log auth success cert pointers fibers rare
  refine (add_le_add_left (add_le_add_left cap (1 / 2 ^ 204)) (1 / 2 ^ 415)).trans_lt ?_
  norm_num [choices, Calls, Digest, BitString.card]

set_option maxRecDepth 4096 in
open Classical in
/-- One budget per deterministic, resolved tile checkpoint suffices.
The game representation and correspondence with the verifier are
still hypotheses. The test only sees its connected records. -/
theorem reachable512 {P : Type} (layout : Layout X Digest)
    (program : Checkpoints X Digest P)
    (A : QuantumOracleAlg X Digest W) (init : ‖A.init‖ ≤ 1)
    (log : Fin Calls → (X × Digest × W) → Record X Digest)
    (auth : Authentic A Calls log) (success : X × Digest × W → Prop)
    (cert : ∀ a, success a →
      let d := List.ofFn fun j => log j a
      layout.Collides d ∨ ∃ j, check layout program (slice layout d (log j a).1)
        (log j a).1 (log j a).2)
    (pointers : ∀ a, (layout.inputs a).length ≤ 2 ^ 16)
    (fibers : ∀ x v, (layout.fiber x v).length ≤ 1024 * 189 ^ 2)
    (bound : ∀ (D : OracleDB X Digest) (x : X), D x = none →
      ¬ layout.Bad (HashDependencies.mark layout program) (entries D) →
      ∀ i p, Runs layout (slice layout (entries D) x) (program.parse i x) p →
        LocalCover (program.test p (slice layout (entries D) x))) :
    (𝔼 H : X → Digest, measureProb (A.runAt addStep H Calls) (univ.filter success))
      + 1 / 2 ^ 204 + 1 / 2 ^ 415 < 1 / 2 ^ 179 := by
  refine conditional512 layout (HashDependencies.mark layout program) A init log auth success
    ?_ pointers fibers ?_
  · intro a ha
    rcases cert a ha with h | ⟨j, h⟩
    · exact .inl h
    · exact .inr ⟨log j a, List.mem_ofFn.mpr ⟨j, rfl⟩, (one_slice layout program _ _ _).mpr h⟩
  · intro d x hx good
    have fn : Functional (entries d) := by
      intro a ha b hb eq
      have h := mem_entries.mp ha
      rw [eq, mem_entries.mp hb] at h
      exact (Option.some.inj h).symm
    exact reachable_cover layout program _ x fn good (bound d x hx good)

private def raw (X : Type) : Layout X Digest where
  chain _ y := y
  fiber _ y := [y]
  inputs _ := []
  previous _ := 0
  contains _ _ := List.mem_singleton_self _

open Classical in
/-- Raw collisions are charged in a separate experiment before
revealing any index tables. -/
theorem collision512 (A : QuantumOracleAlg X Digest W) (init : ‖A.init‖ ≤ 1)
    (log : Fin Calls → (X × Digest × W) → Record X Digest)
    (auth : Authentic A Calls log) (success : X × Digest × W → Prop)
    (cert : ∀ a, success a → ∃ j k, (log j a).1 ≠ (log k a).1 ∧
      (log j a).2 = (log k a).2) :
    (𝔼 H : X → Digest, measureProb (A.runAt addStep H Calls) (univ.filter success))
      < 1 / 2 ^ 204 := by
  have cap := recorded_bound (raw X) (fun _ _ _ => False) (bitStringQromRange 512)
    A Calls init log auth success (by
      intro a ha
      obtain ⟨j, k, ne, eq⟩ := cert a ha
      exact .inl ⟨log j a, List.mem_ofFn.mpr ⟨j, rfl⟩,
        log k a, List.mem_ofFn.mpr ⟨k, rfl⟩, ne, .inl eq⟩)
    (B := 0) (L := 1) (K := 0) (by intro; exact le_rfl) (by intros; exact le_rfl) (by
      intro D x _ _
      exact ⟨[], le_rfl, fun _ ⟨_, _, _, h⟩ => h.elim⟩)
  refine cap.trans_lt ?_
  norm_num [choices, Calls, Digest, BitString.card]

end HashDependencies

#print axioms HashDependencies.conditional512
#print axioms HashDependencies.collision512
#print axioms HashDependencies.reachable512
