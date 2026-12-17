import ScannedRows

/-! The 225 frozen projection roles, tiled in their registry order.
The enrolled weight grids have five to eight base-128 digits. -/
namespace TileMap
noncomputable section

set_option maxHeartbeats 800000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

abbrev Role := Fin 225

def count (s : Role) : ℕ := if s.val = 224 then 16 else if s.val%7 < 4 then 1 else 2

def before (s : Role) := 10*(s.val/7) + s.val%7 + (s.val%7-4)

structure Tile where
  role : Role
  part : Fin (count role)

theorem sizes (s : Role) :
    (s.val = 224 ∧ count s = 16) ∨
    (s.val < 224 ∧ s.val%7 < 4 ∧ count s = 1) ∨
    (s.val < 224 ∧ 4 ≤ s.val%7 ∧ count s = 2) := by
  unfold count
  split_ifs <;> omega

def index (t : Tile) : Fin 336 :=
  ⟨before t.role + t.part.val,by
    have := t.part.isLt
    have h := sizes t.role
    unfold before
    omega⟩

def locate (i : Fin 336) : Tile :=
  let n := i.val
  let s : Role := ⟨if n ≥ 320 then 224 else
      7*(n/10)+(if n%10 < 4 then n%10 else 4+(n%10-4)/2), by
    split_ifs <;> omega⟩
  ⟨s,⟨n-before s,by
    simp only [s,count,before]
    split_ifs <;> omega⟩⟩

theorem right (i : Fin 336) : index (locate i) = i := by
  apply Fin.ext
  simp only [index,locate,before]
  split_ifs <;> omega

theorem injective : Function.Injective index := by
  rintro ⟨s,p⟩ ⟨s',p'⟩ h
  have eq := congrArg Fin.val h
  simp only [index,before] at eq
  have a := p.isLt
  have b := p'.isLt
  have hs := sizes s
  have ht := sizes s'
  have key : s = s' := by
    apply Fin.ext
    rcases lt_trichotomy (s.val/7) (s'.val/7) with h|h|h <;> omega
  subst s'
  have : p = p' := Fin.ext (by omega)
  subst p'
  rfl

theorem left (t : Tile) : locate (index t) = t := injective (right _)

def order : Tile ≃ Fin 336 where
  toFun := index
  invFun := locate
  left_inv := left
  right_inv := right

def total (s : Role) : ℕ :=
  if s.val = 224 then 128256
  else if s.val%7 = 1 ∨ s.val%7 = 2 then 1024
  else if s.val%7 = 4 ∨ s.val%7 = 5 then 14336
  else 4096

def width (s : Role) : ℕ := if s.val%7 = 6 then 14 else 12

def k (s : Role) : ℕ := if s.val%7 = 6 then 14336 else 4096

def stride (s : Role) : ℕ := if s.val%7 = 6 then 2048 else 8192

def offset (t : Tile) := stride t.role * t.part.val

def rows (t : Tile) := min (stride t.role) (total t.role - offset t)

def low (t : Tile) := 18-width t.role

def rowBits (t : Tile) := if rows t ≤ 1024 then 10 else if rows t ≤ 2048 then 11
  else if rows t ≤ 4096 then 12 else 13

def high (t : Tile) := rowBits t - low t

def first (t : Tile) := 3+high t

def identifier (t : Tile) := 16+4096*t.role.val+16*t.part.val

theorem pitch (s : Role) {d : ℕ} (a : 5 ≤ d) (b : d ≤ 8) :
    2^2 < d ∧ d ≤ 2^3 ∧ 2^(width s-1) < k s ∧ k s ≤ 2^width s ∧
    4096 ≤ k s ∧ stride s = 2^(28-(width s+3)) := by
  unfold stride k width
  split_ifs <;> omega

theorem range (s : Role) :
    stride s * (count s - 1) < total s ∧ total s ≤ stride s * count s := by
  have := sizes s
  unfold stride total
  split_ifs <;> omega

theorem extent (t : Tile) :
    1024 ≤ rows t ∧ rows t ≤ stride t.role ∧ offset t + rows t ≤ total t.role ∧
    offset t < 2^32 := by
  have := sizes t.role
  have h := t.part.isLt
  unfold rows offset total stride
  split_ifs <;> omega

theorem dyadic (t : Tile) :
    2^(rowBits t-1) < rows t ∧ rows t ≤ 2^rowBits t ∧
    min 18 (width t.role + rowBits t) = 18 ∧
    low t + high t = rowBits t ∧ first t = 3+rowBits t-low t := by
  have m := extent t
  have n : stride t.role ≤ 8192 := by unfold stride; split <;> decide
  unfold first high low width rowBits
  split_ifs <;> omega

theorem covers (s : Role) (i : Fin (total s)) :
    ∃! p : Fin (count s), offset ⟨s,p⟩ ≤ i.val ∧ i.val < offset ⟨s,p⟩ + rows ⟨s,p⟩ := by
  have a := range s
  let p : Fin (count s) := ⟨i.val/stride s,by
    unfold stride at *
    split_ifs at * <;> omega⟩
  refine ⟨p,?_,?_⟩
  · simp only [p,offset,rows,stride]
    split_ifs <;> omega
  · intro j hj
    apply Fin.ext
    simp only [p,offset,rows,stride] at hj ⊢
    split_ifs at * <;> omega

theorem distinct {t u : Tile} {v w : Fin 4} (eq : identifier t + v.val = identifier u + w.val) :
    t = u ∧ v = w := by
  rcases t with ⟨s,p⟩
  rcases u with ⟨s',p'⟩
  simp only [identifier] at eq
  have := sizes s
  have b := sizes s'
  have r : s = s' := Fin.ext (by omega)
  subst s'
  have h : p = p' := Fin.ext (by omega)
  subst p'
  exact ⟨rfl,Fin.ext (by omega)⟩

theorem idRange (t : Tile) (v : Fin 4) :
    16 ≤ identifier t + v.val ∧ identifier t + v.val < 2^32 := by
  have := sizes t.role
  unfold identifier
  omega

def base (s : Role) := 16+2*64+65*4096*2+69*s.val+64*before s

def stop (s : Role) := base s+69+64*count s

def rootAt (t : Tile) := base t.role+69+64*t.part.val

theorem endpoints : base 0 = 532624 ∧ stop 224 = 569653 ∧ 569653 ≤ 2*2^20 := by
  decide +kernel

theorem nextRole {s u : Role} (h : s.val+1 = u.val) :
    before s + count s = before u ∧ stop s = base u := by
  have a := sizes s
  unfold stop base before
  by_cases e : s.val%7 = 6 <;> omega

theorem disjoint {s u : Role} (h : s.val < u.val) : stop s ≤ base u := by
  have a := sizes s
  unfold stop base before
  rcases lt_trichotomy (s.val/7) (u.val/7) with e|e|e <;> omega

theorem region (t : Tile) :
    532624 ≤ base t.role ∧ base t.role + 69 ≤ rootAt t ∧
    rootAt t + 64 ≤ stop t.role ∧ stop t.role ≤ 569653 := by
  have a := sizes t.role
  have b := t.part.isLt
  unfold rootAt stop base before
  omega

theorem byOffset {t u : Tile} (hs : t.role = u.role) (ho : offset t = offset u) :
    t = u := by
  rcases t with ⟨s,p⟩
  rcases u with ⟨r,q⟩
  change s = r at hs
  subst r
  simp only [offset,stride] at ho
  have key : p = q := Fin.ext (by split_ifs at ho <;> omega)
  subst q
  rfl

end
end TileMap
