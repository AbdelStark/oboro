import LoggedOracle

/-! Copy one binary measurement of the private state before each query.
A fresh, protected bit retains each decision. -/
namespace MeasurementBit
open LoggedOracle Cslib Cslib.Quantum Cslib.Crypto.QROM Finset
noncomputable section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192

variable {X Y W : Type} [Fintype X] [Fintype Y] [Fintype W] {q : ℕ}

abbrev Tags (q : ℕ) := Fin q → Bool
abbrev Tagged (X Y W : Type) [Fintype X] [Fintype Y] [Fintype W] (q : ℕ) :=
  ValueState X Y (W × Tags q)

abbrev Operation (X Y W : Type) [Fintype X] [Fintype Y] [Fintype W] (q : ℕ) :=
  Tags q → ValueState X Y W →ₗᵢ[ℂ] ValueState X Y W

abbrev Readout (X Y W : Type) := X → Y → W → Bool

def emptyTags (q : ℕ) : Tags q := fun _ => false

def part (ψ : Tagged X Y W q) (b : Tags q) : ValueState X Y W :=
  WithLp.toLp 2 fun (x,y,w) => ψ.ofLp (x,y,w,b)

def flip (n : ℕ) (u : Bool) (b : Tags q) : Tags q :=
  fun i => if i.val = n then Bool.xor (b i) u else b i

theorem flip_twice (n : ℕ) (u : Bool) (b : Tags q) : flip n u (flip n u b) = b := by
  funext j
  by_cases eq : j.val = n <;> cases u <;> cases e : b j <;> simp [flip,eq,e]

private def move (n : ℕ) (u : Readout X Y W) :
    X × Y × W × Tags q ≃ X × Y × W × Tags q where
  toFun := fun (x,y,w,b) => (x,y,w,flip n (u x y w) b)
  invFun := fun (x,y,w,b) => (x,y,w,flip n (u x y w) b)
  left_inv := by rintro ⟨x,y,w,b⟩; simp [flip_twice]
  right_inv := by rintro ⟨x,y,w,b⟩; simp [flip_twice]

theorem norm_sq (ψ : Tagged X Y W q) : ‖ψ‖ ^ 2 = ∑ b, ‖part ψ b‖ ^ 2 := by
  let e : (Tags q × X × Y × W) ≃ X × Y × W × Tags q :=
    { toFun := fun (b,x,y,w) => (x,y,w,b)
      invFun := fun (x,y,w,b) => (b,x,y,w)
      left_inv := fun _ => rfl
      right_inv := fun _ => rfl }
  rw [EuclideanSpace.norm_sq_eq, ← e.sum_comp, Fintype.sum_prod_type]
  exact sum_congr rfl fun b _ => (EuclideanSpace.norm_sq_eq (part ψ b)).symm

private def control (g : Operation X Y W q) :
    Tagged X Y W q →ₗᵢ[ℂ] Tagged X Y W q where
  toFun ψ := WithLp.toLp 2 fun (x,y,w,b) => (g b (part ψ b)).ofLp (x,y,w)
  map_add' ψ φ := by
    ext ⟨x,y,w,b⟩
    change (g b (part ψ b + part φ b)).ofLp (x,y,w) = _
    rw [map_add]
    rfl
  map_smul' c ψ := by
    ext ⟨x,y,w,b⟩
    change (g b (c • part ψ b)).ofLp (x,y,w) = _
    rw [map_smul]
    rfl
  norm_map' ψ := by
    apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
    rw [norm_sq, norm_sq]
    refine sum_congr rfl fun b _ => ?_
    change ‖g b (part ψ b)‖^2 = _
    rw [LinearIsometry.norm_map]

def switch (n : ℕ) (u : Readout X Y W) (g : Operation X Y W q) :=
  ((LinearIsometryEquiv.piLpCongrLeft 2 ℂ ℂ (move (q := q) n u)).toLinearIsometry).comp (control g)

theorem switched (n : ℕ) (u : Readout X Y W) (g : Operation X Y W q)
    (ψ : Tagged X Y W q) (x : X) (y : Y) (w : W) (b : Tags q) :
    (part (switch n u g ψ) b).ofLp (x,y,w) =
      let p := flip n (u x y w) b
      (g p (part ψ p)).ofLp (x,y,w) := rfl

variable [AddCommGroup Y]

open Classical in
def project (start x : X) (ψ : ValueState X Y W) : ValueState X Y W :=
  WithLp.toLp 2 fun (a,y,w) => if a = start then ψ.ofLp (x,y,w) else 0

def save (i : Fin q) (w : W × Tags q) := i.val == 0 || w.2 i

variable (start : X) (w0 : W) (G : ℕ → Gate X Y (W × Tags q) q)
    (h : X → Y) (i : Fin q) (t : Tape X Y q) (b : Tags q)

local notation "B" => before save start (w0,emptyTags q) G h
local notation "D" => after save start (w0,emptyTags q) G h

theorem coherent (no : (i.val == 0 || b i) = false) :
    part (D i t) b = valueOracle addStep h (part (B i t) b) := by
  ext ⟨x,y,w⟩
  rw [valueOracle_apply,addStep_apply]
  exact coherentAt save start (w0,emptyTags q) G h i t x y (w,b) no

open Classical in
theorem classicalCall (yes : (i.val == 0 || b i) = true) :
    part (D i t) b =
      if h (t i).1 = (t i).2 then
        project start (t i).1 (part (B i (Function.update t i (start,0))) b)
      else 0 := by
  ext ⟨x,y,w⟩
  have first : ∀ j : Fin q, j.val = 0 → ∀ w : W × Tags q, save j w = true := by
    intro j e w
    simp [save,e]
  refine (collapseAt save start (w0,emptyTags q) G first h i t x y (w,b) yes).trans ?_
  by_cases eq : h (t i).1 = (t i).2 <;> simp [eq,project,part]


end
end MeasurementBit
