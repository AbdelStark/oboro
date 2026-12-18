import M31Tower
import Mathlib.Data.ZMod.Basic

/-! Unsigned word semantics for the public receiver's M31 arithmetic. -/
namespace MersenneWords
open M31Tower
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192

abbrev U := 4294967296
abbrev B := 2147483648
abbrev D := 18446744073709551616

def wrapSub (x y : ℕ) := (x+U-y)%U
def cut (x : ℕ) := min x (wrapSub x p)
def fold (x : ℕ) := x%B+x/B
def chunk (x : ℕ) := x%B+x/B%B+x/(B*B)
def new32 (x : ℕ) := cut (fold x)
def new64 (x : ℕ) := new32 ((fold (fold x))%U)

theorem reduce (x : ℕ) (bound : x < 2*p) : cut x = x % p := by
  unfold cut wrapSub
  unfold p U at *
  omega

theorem fold_eq (x : ℕ) : fold x % p = x % p := by
  unfold fold
  unfold p B
  omega

theorem chunk_eq (x : ℕ) : chunk x % p = x % p := by
  unfold chunk
  rw [← Nat.div_div_eq_div_mul]
  unfold p B
  omega

theorem from32 (x : ℕ) (bound : x < U) :
    fold x < U ∧ new32 x = x%p := by
  have sm : fold x < 2*p := by unfold fold B; unfold U at bound; unfold p; omega
  exact ⟨lt_trans sm (by decide), (reduce _ sm).trans (fold_eq _)⟩

theorem from64 (x : ℕ) (bound : x < D) :
    fold x < D ∧ fold (fold x) < U ∧ new64 x = x%p := by
  have first : fold x < 10737418239 := by unfold fold B; unfold D at bound; omega
  have next : fold (fold x) < U := by
    change fold x % B + fold x / B < U
    unfold B U
    omega
  refine ⟨lt_trans first (by decide),next,?_⟩
  rw [new64,Nat.mod_eq_of_lt next,(from32 _ next).2,fold_eq,fold_eq]

theorem add (x y : F) :
    x.val+y.val < U ∧ cut (x.val+y.val) = (x+y).val := by
  have sm := Nat.add_lt_add (ZMod.val_lt x) (ZMod.val_lt y)
  rw [ZMod.val_add]
  rw [← two_mul] at sm
  exact ⟨lt_trans sm (by decide), reduce _ sm⟩

def minus (a b : ℕ) :=
  let d := wrapSub a b
  min d ((d+p)%U)

theorem sub (x y : F) : minus x.val y.val = (x-y).val := by
  have lx := ZMod.val_lt x
  have ly := ZMod.val_lt y
  have lz := ZMod.val_lt (x-y)
  have ex := ZMod.val_add (x-y) y
  rw [sub_add_cancel] at ex
  unfold minus wrapSub
  unfold p at lx ly lz ex
  unfold p U
  dsimp only
  omega

theorem neg (x : F) : (if x.val = 0 then 0 else p-x.val) = (-x).val := by
  have e := sub 0 x
  rw [zero_sub,ZMod.val_zero] at e
  rw [← e]
  have l := ZMod.val_lt x
  dsimp only [minus,wrapSub,U,p]
  unfold p at l
  split <;> omega

def half (x : ℕ) := x/2 + x%2 * 1073741824

theorem halve (x : F) : half x.val < p ∧ (half x.val : F) + (half x.val : F) = x := by
  have l := ZMod.val_lt x
  have a : half x.val < p := by unfold half; unfold p at *; omega
  have e : (half x.val+half x.val)%p = x.val := by unfold half; unfold p at *; omega
  refine ⟨a,?_⟩
  rw [← Nat.cast_add,← ZMod.natCast_mod,e,ZMod.natCast_zmod_val]

theorem limit (x y : F) : x.val*y.val ≤ (p-1)^2 := by
  rw [sq]
  exact Nat.mul_le_mul (Nat.le_sub_one_of_lt (ZMod.val_lt _)) (Nat.le_sub_one_of_lt (ZMod.val_lt _))

def partial32 (s : ℕ) := s%U%B + (s/B)%U

theorem single (x y : F) :
    let s := x.val*y.val
    s < D ∧ s/B < U ∧ partial32 s < U ∧ cut (partial32 s) = (x*y).val := by
  have h := limit x y
  have s : x.val*y.val < D := lt_of_le_of_lt h (by decide)
  have step : x.val*y.val/B < U := by unfold D at s; unfold U B; norm_num [p] at h; omega
  have sm : fold (x.val*y.val) < 2*p := by
    norm_num [p] at h
    unfold fold B p
    omega
  have f : partial32 (x.val*y.val) = fold (x.val*y.val) := by
    unfold partial32 fold
    rw [Nat.mod_mod_of_dvd _ (show B ∣ U by decide),Nat.mod_eq_of_lt step]
  exact ⟨s,step,by rw [f];exact lt_trans sm (by decide),by rw [f,reduce _ sm,fold_eq,ZMod.val_mul]⟩

def twice (s : ℕ) := s%U/2 + s/U%U

theorem doubled (x y : F) :
    let s := x.val*(2*y.val)
    2*y.val < U ∧ s < D ∧ twice s < U ∧ cut (twice s) = (x*y).val := by
  dsimp only
  rw [Nat.mul_left_comm x.val]
  have h := limit x y
  have ly := ZMod.val_lt y
  norm_num [p] at h ly
  have eq : twice (2*(x.val*y.val)) = partial32 (x.val*y.val) := by
    unfold twice partial32 U B
    omega
  rw [eq]
  exact ⟨by unfold U;omega,by unfold D;omega,(single x y).2.2⟩

theorem two_products (x y z w : F) :
    let s := x.val*y.val + z.val*w.val
    s < 2^63 ∧ chunk s < U ∧ new32 (chunk s) = (x*y+z*w).val := by
  have l := Nat.add_le_add (limit x y) (limit z w)
  have size := lt_of_le_of_lt l (show (p-1)^2+(p-1)^2 < 2^63 by decide)
  have small : chunk (x.val*y.val+z.val*w.val) < U := by
    unfold chunk B U
    norm_num at size
    omega
  refine ⟨size,small,?_⟩
  rw [(from32 _ small).2,chunk_eq,← ZMod.val_natCast,Nat.cast_add,Nat.cast_mul,
    Nat.cast_mul]
  simp only [ZMod.natCast_zmod_val]

/-- Every local lane holds at most four products before a fold.
The block total may take one more chunk after 2^20 full groups. -/
def products (pairs : List (F × F)) :=
  (pairs.map fun xy => xy.1.val * xy.2.val).sum

theorem block (pairs : List (F × F)) (length : pairs.length ≤ 4) :
    products pairs < D ∧ chunk (products pairs) ≤ 2*p+3 ∧
    (chunk (products pairs) : F) = (pairs.map fun xy => xy.1 * xy.2).sum := by
  have top : products pairs ≤ pairs.length * (p-1)^2 := by
    have le := List.sum_le_length_nsmul (pairs.map fun xy => xy.1.val * xy.2.val) ((p-1)^2) (by
      intro n mem
      obtain ⟨⟨a,b⟩,_,rfl⟩ := List.mem_map.mp mem
      exact limit a b)
    simpa [products] using le
  have fit : products pairs < D := lt_of_le_of_lt (top.trans (Nat.mul_le_mul_right _ length))
    (by decide)
  refine ⟨fit,?_,?_⟩
  · unfold chunk B p
    unfold D at fit
    omega
  · rw [← ZMod.natCast_mod,chunk_eq,ZMod.natCast_mod,products,Nat.cast_list_sum,List.map_map]
    simp [Function.comp_def]

theorem sharp : 4*(p-1)^2 < D ∧ D ≤ 5*(p-1)^2 := by decide

def total (seed : F) (cells : List (List (F × F))) :=
  seed.val+(cells.map fun xs => chunk (products xs)).sum

theorem charge (seed : F) (cells : List (List (F × F)))
    (length : cells.length ≤ 2^20+1) (small : ∀ xs ∈ cells, xs.length ≤ 4) :
    total seed cells < D ∧ new64 (total seed cells) =
      (seed + (cells.flatten.map fun xy => xy.1 * xy.2).sum).val := by
  have fit : total seed cells < D := by
    have le := List.sum_le_length_nsmul (cells.map fun xs => chunk (products xs)) (2*p+3) (by
      intro n mem
      obtain ⟨xs,incl,rfl⟩ := List.mem_map.mp mem
      exact (block xs (small xs incl)).2.1)
    rw [List.length_map,smul_eq_mul] at le
    exact lt_trans (Nat.add_lt_add_of_lt_of_le (ZMod.val_lt seed)
      (le.trans (Nat.mul_le_mul_right _ length))) (by decide)
  have reduced (t : List (List (F × F))) (sm : ∀ xs ∈ t, xs.length ≤ 4) :
      (((t.map fun xs => chunk (products xs)).sum : ℕ) : F) =
        (t.flatten.map fun xy => xy.1 * xy.2).sum := by
    induction t with
    | nil => simp
    | cons hd tl ih =>
      rw [List.map_cons,List.sum_cons,Nat.cast_add,(block hd (sm hd (by simp))).2.2,
        ih (fun xs a => sm xs (List.mem_cons_of_mem _ a))]
      simp
  refine ⟨fit,?_⟩
  rw [(from64 _ fit).2.2,← ZMod.val_natCast,total,Nat.cast_add,reduced cells small,
    ZMod.natCast_zmod_val]

/-- At each prefix the running unsigned sum is still in range. -/
theorem prefix_fit (seed : F) {cells more : List (List (F × F))}
    (length : (cells++more).length ≤ 2^20+1)
    (small : ∀ xs ∈ cells++more, xs.length ≤ 4) : total seed cells < D := by
  exact (charge seed cells (by simp at length; omega)
    (fun xs a => small xs (List.mem_append.mpr (.inl a)))).1

theorem inverses : (3 : F)*1431655765 = 1 ∧ (45 : F)*811271600 = 1 := by decide

end
end MersenneWords
