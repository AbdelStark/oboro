import FrozenDecoder

/-! Return the single BF16 answer allowed by the two integer endpoints. -/
namespace ProjectionCheck
open FrozenDecoder (Source Reading Test sums grouping norm)
open GroupEnvelope (center radius boundAt)
open GroupedPoint (Start Schedule)
open PlaneBounds (Norm bound)
open BinaryRounding (round)
section
set_option maxHeartbeats 1000000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

def endpoints (e : ℕ) (x : ℤ) (r : ℕ) : Option ℕ := do
  let u ← round e (x - r)
  if round e (x + r) = some u then some u else none

theorem same {e r u : ℕ} {x : ℤ} :
    endpoints e x r = some u ↔ round e (x - r) = some u ∧ round e (x + r) = some u := by
  unfold endpoints
  cases h : round e (x - r) with
  | none => simp
  | some v =>
    simp only [bind,Option.bind]
    split <;> simp_all [eq_comm]

/-- Every group, including an unused one, must meet both bounds. -/
def evaluate (e : ℕ) (m : Schedule) (b : Fin 15 → ℕ) (c : Start → ℤ) : Option ℕ :=
  if ∀ g, (c g).natAbs ≤ boundAt m b g ∧ boundAt m b g + (c g).natAbs ≤ 1073741823 then
    endpoints e (center c) (radius m b)
  else none

def read (s : Source) (r : Reading) (j grid : ℕ) (q : Fin 8 → Norm) : Option ℕ :=
  evaluate (grid+r.grid) (grouping s r j) (bound s.k q (norm s r)) (sums r j)

theorem accepted {s : Source} {r : Reading} {j grid u : ℕ} {q : Fin 8 → Norm} :
    read s r j grid q = some u ↔ Test s r j grid q u := by
  unfold read evaluate
  constructor
  · intro h
    split at h
    · rename_i good
      exact ⟨fun g => (good g).1,fun g => (good g).2,(same.mp h).1,(same.mp h).2⟩
    · contradiction
  · intro h
    rw [ite_eq_left (fun g => ⟨h.magnitude g,h.span g⟩)]
    exact same.mpr ⟨h.low,h.high⟩

theorem unique {s : Source} {r : Reading} {j grid u v : ℕ} {q : Fin 8 → Norm}
    (a : Test s r j grid q u) (b : Test s r j grid q v) : u = v :=
  Option.some.inj ((accepted.mpr a).symm.trans (accepted.mpr b))

end
end ProjectionCheck
