import LoggedOracle

/-! A reversible one-bit control for the next measurement decision. -/
namespace MeasurementBit
open LoggedOracle Cslib Cslib.Quantum Cslib.Crypto.QROM Finset
noncomputable section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192

variable {X Y W : Type} [Fintype X] [Fintype Y] [Fintype W]

abbrev Tagged (X Y W : Type) [Fintype X] [Fintype Y] [Fintype W] :=
  ValueState X Y (W × Bool)

def part (ψ : Tagged X Y W) (b : Bool) : ValueState X Y W :=
  WithLp.toLp 2 fun (x,y,w) => ψ.ofLp (x,y,w,b)

theorem norm_sq (ψ : Tagged X Y W) : ‖ψ‖ ^ 2 = ∑ b, ‖part ψ b‖ ^ 2 := by
  let e : (Bool × X × Y × W) ≃ X × Y × W × Bool :=
    { toFun := fun (b,x,y,w) => (x,y,w,b)
      invFun := fun (x,y,w,b) => (b,x,y,w)
      left_inv := fun _ => rfl
      right_inv := fun _ => rfl }
  rw [EuclideanSpace.norm_sq_eq, ← e.sum_comp, Fintype.sum_prod_type]
  exact sum_congr rfl fun b _ => (EuclideanSpace.norm_sq_eq (part ψ b)).symm

def switch (old new : Bool) (g : ValueState X Y W →ₗᵢ[ℂ] ValueState X Y W) :
    Tagged X Y W →ₗᵢ[ℂ] Tagged X Y W where
  toFun ψ := WithLp.toLp 2 fun (x,y,w,b) =>
    (g (part ψ (Equiv.swap old new b))).ofLp (x,y,w)
  map_add' ψ φ := by
    ext ⟨x,y,w,b⟩
    change (g (part ψ (Equiv.swap old new b) + part φ (Equiv.swap old new b))).ofLp (x,y,w) = _
    rw [map_add]
    rfl
  map_smul' c ψ := by
    ext ⟨x,y,w,b⟩
    change (g (c • part ψ (Equiv.swap old new b))).ofLp (x,y,w) = _
    rw [map_smul]
    rfl
  norm_map' ψ := by
    apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
    rw [norm_sq, norm_sq]
    refine Eq.trans ?_ (Equiv.sum_comp (Equiv.swap old new) (fun b => ‖part ψ b‖^2))
    refine sum_congr rfl fun b _ => ?_
    change ‖g (part ψ (Equiv.swap old new b))‖^2 = _
    rw [LinearIsometry.norm_map]

theorem tagged (old new : Bool) (g : ValueState X Y W →ₗᵢ[ℂ] ValueState X Y W)
    (ψ : Tagged X Y W) (v : ValueState X Y W)
    (correct : ∀ b, part ψ b = if b = old then v else 0) (b : Bool) :
    part (switch old new g ψ) b = if b = new then g v else 0 := by
  change g (part ψ (Equiv.swap old new b)) = _
  rw [correct]
  by_cases eq : b = new
  · simp [eq]
  · have ne : Equiv.swap old new b ≠ old := by
      intro c
      exact eq ((Equiv.swap old new).injective (by simpa using c))
    simp [eq,ne]

variable [AddCommGroup Y] {q : ℕ}

open Classical in
def project (start x : X) (ψ : ValueState X Y W) : ValueState X Y W :=
  WithLp.toLp 2 fun (a,y,w) => if a = start then ψ.ofLp (x,y,w) else 0

def save (i : Fin q) (w : W × Bool) := i.val == 0 || w.2

variable (start : X) (w0 : W) (G : ℕ → Gate X Y (W × Bool) q)
    (h : X → Y) (i : Fin q) (t : Tape X Y q) (b : Bool)

local notation "B" => before save start (w0,true) G h
local notation "D" => after save start (w0,true) G h

theorem coherent (no : (i.val == 0 || b) = false) :
    part (D i t) b = valueOracle addStep h (part (B i t) b) := by
  ext ⟨x,y,w⟩
  rw [valueOracle_apply,addStep_apply]
  exact coherentAt save start (w0,true) G h i t x y (w,b) no

open Classical in
theorem classicalCall (yes : (i.val == 0 || b) = true) :
    part (D i t) b =
      if h (t i).1 = (t i).2 then
        project start (t i).1 (part (B i (Function.update t i (start,0))) b)
      else 0 := by
  ext ⟨x,y,w⟩
  have first : ∀ j : Fin q, j.val = 0 → ∀ w : W × Bool, save j w = true := by
    intro j e w
    simp [save,e]
  refine (collapseAt save start (w0,true) G first h i t x y (w,b) yes).trans ?_
  by_cases eq : h (t i).1 = (t i).2 <;> simp [eq,project,part]

theorem zero (pre : part (B i t) b = 0)
    (reset : part (B i (Function.update t i (start,0))) b = 0) :
    part (D i t) b = 0 := by
  cases m : (i.val == 0 || b)
  · rw [coherent _ _ _ _ _ _ _ m,pre,map_zero]
  · rw [classicalCall _ _ _ _ _ _ _ m,reset]
    split
    · ext ⟨x,y,w⟩
      simp [project]
    · rfl


end
end MeasurementBit
