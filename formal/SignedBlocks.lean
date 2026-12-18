import BlockMatrix

/-! Read the same columns directly into signed, row-major blocks. -/
namespace SignedBlocks
open PackingWire BlockMatrix
section
set_option maxHeartbeats 550000
set_option maxRecDepth 8192

variable {n w h i c r : Nat} {s t : Cursor} {x y : Array Int}

def columns (r w h : Nat) : Nat → Nat → Array Int → Read (Array Int)
  | _,0,x => pure x
  | c,n+1,x => do
    let z ← column (height r h)
    guard (z.size = height r h)
    columns r w h (c+1) n (store h w c z (height r h) 0 x)

def blocks (r w : Nat) : Nat → Nat → Array Int → Read (Array Int)
  | _,0,x => pure x
  | h,n+1,x => do
    let z ← columns r w h 0 w x
    blocks r w (h+1) n z

def read (r w : Nat) : Read (Array Int) := do
  guard (0 < r ∧ r ≤ 8192 ∧ 0 < w ∧ w ≤ 15)
  blocks r w 0 ((r+255)/256) (Array.replicate (r*w) 0)

theorem guarded {α : Type} {P : Prop} [Decidable P] {f : Unit → Read α} {a : α}
    (ok : ((guard P : Read Unit) >>= f).run s = some (a,t)) :
    P ∧ (f ()).run s = some (a,t) := by
  by_cases h : P
  · exact ⟨h,by simpa only [guard,h,ite_true,pure_bind] using ok⟩
  · simp only [guard,ite_eq_right h] at ok
    cases show none = some (a,t) from ok

theorem across (ok : (columns r w h c n x).run s = some (y,t)) :
    Columns r w h c n s x t y := by
  induction n generalizing c x s with
  | zero =>
    rw [columns,StateT.run_pure] at ok
    cases ok
    exact .stop
  | succ n ih =>
    rw [columns,StateT.run_bind] at ok
    obtain ⟨⟨z,u⟩,first,tail⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨len,rest⟩ := guarded tail
    exact .next first len (ih rest)

theorem down (ok : (blocks r w h n x).run s = some (y,t)) :
    Blocks r w h n s x t y := by
  induction n generalizing h x s with
  | zero =>
    rw [blocks,StateT.run_pure] at ok
    cases ok
    exact .stop
  | succ n ih =>
    rw [blocks,StateT.run_bind] at ok
    obtain ⟨⟨z,u⟩,first,tail⟩ := Option.bind_eq_some_iff.mp ok
    exact .next (across first) (ih tail)

theorem trace (ok : (read r w).run s = some (y,t)) :
    Blocks r w 0 ((r+255)/256) s (Array.replicate (r*w) 0) t y := by
  unfold read at ok
  exact down (guarded ok).2


end
end SignedBlocks
