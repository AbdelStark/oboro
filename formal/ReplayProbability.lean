import ClassicalQueries

/-! Classical query histories, including repetitions, have the same records
as the corresponding branch of the coherent implementation. -/
namespace ReplayProbability
open Cslib Cslib.Quantum Cslib.Crypto.QROM LoggedOracle ClassicalQueries
open scoped BigOperators
noncomputable section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192

variable {X Y W : Type} [Fintype X] [Fintype Y] [Fintype W] [AddCommGroup Y] {q : ℕ}

def padded (start : X) (r : ℕ) (ask : Next X Y W) (h : X → Y) (a : Output X Y W)
    (n : ℕ) :=
  List.replicate (r+1) (start,h start) ++ (a.1,h a.1) :: (history ask h a n).reverse

variable (start : X) (A : QuantumOracleAlg X Y W)
  (fits : A.queries+2 ≤ q) (ask : Next X Y W) (h : X → Y) (a : Output X Y W)

local notation "T" => record start A fits ask h a

open Classical in
private def fill (p : X × Y) := if p.1 = start then (start,h start) else p

omit [Fintype X] [Fintype Y] [Fintype W] [AddCommGroup Y] in
private theorem reply (x : X) : fill start h (x,h x) = (x,h x) := by
  unfold fill
  split
  · rename_i e
    change x = start at e
    rw [e]
  · rfl

private theorem first (n : ℕ) : T n ⟨0,by omega⟩ = (start,h start) := by
  have ne : (⟨0,by omega⟩ : Fin q) ≠ outSlot A fits := by
    intro eq
    simpa [outSlot] using congrArg Fin.val eq
  rw [early _ _ _ _ _ _ _ _ (by simp),record,Function.update_of_ne ne,seed,Function.update_self]

private theorem front (j : Fin q) (e : j.val < A.queries+1) :
    fill start h (T 0 j) = (start,h start) := by
  have ne : j ≠ outSlot A fits := by intro eq; rw [eq] at e; simp [outSlot] at e
  rw [record,Function.update_of_ne ne,seed]
  by_cases z : j.val = 0
  · have eq : j = ⟨0,by omega⟩ := Fin.ext z
    rw [eq,Function.update_self,reply]
  · have neq : j ≠ ⟨0,by omega⟩ := fun p => z (congrArg Fin.val p)
    rw [Function.update_of_ne neq]
    simp [fill]

private theorem layout (n : ℕ) (room : A.queries+2+n ≤ q) :
    (List.ofFn fun i : Fin (A.queries+2+n) => fill start h (T n (i.castLE room))) =
      padded start A.queries ask h a n := by
  induction n with
  | zero =>
    change (List.ofFn fun i : Fin (A.queries+2) => fill start h (T 0 (i.castLE room))) = _
    rw [List.ofFn_succ',List.concat_eq_append]
    have eq : (List.ofFn fun i : Fin (A.queries+1) =>
        fill start h (T 0 (i.castSucc.castLE room))) =
        List.replicate (A.queries+1) (start,h start) := by
      rw [← List.ofFn_const]
      exact congrArg List.ofFn (funext fun i => front start A fits ask h a _ i.isLt)
    rw [eq,show (Fin.last (A.queries+1)).castLE room = outSlot A fits from rfl,
      output,reply]
    simp only [padded,history,List.reverse_nil]
  | succ n ih =>
    have p : A.queries+2+n < q := room
    change (List.ofFn fun i : Fin (A.queries+2+n+1) => fill start h (T (n+1) (i.castLE room))) = _
    rw [List.ofFn_succ',List.concat_eq_append]
    have eq : (List.ofFn fun i : Fin (A.queries+2+n) =>
        fill start h (T (n+1) (i.castSucc.castLE room))) =
        padded start A.queries ask h a n := by
      rw [← ih p.le]
      apply congrArg List.ofFn
      funext i
      have ne : i.castSucc.castLE room ≠ ⟨_,p⟩ := fun e => i.isLt.ne (congrArg Fin.val e)
      rw [record.eq_2]
      simp only [dite_eq_left p,Function.update_of_ne ne]
      rfl
    rw [eq,record.eq_2]
    have last : (Fin.last (A.queries+2+n)).castLE room = ⟨_,p⟩ := rfl
    simp [last,p,reply,padded,history]

theorem aligned (pos : 0 < q) :
    (List.ofFn fun j => saved pos j (embed start A fits ask h a)) =
      padded start A.queries ask h a (q-(A.queries+2)) := by
  let n := q-(A.queries+2)
  have size : A.queries+2+n = q := Nat.add_sub_of_le fits
  rw [← layout start A fits ask h a n size.le,List.ofFn_congr size.symm]
  apply congrArg List.ofFn
  funext j
  classical
  let v := T n (j.castLE size.le)
  exact congrArg (fun b : X × Y => if v.1 = b.1 then b else v)
    (first start A fits ask h a n)

open Classical in
/-- The probability in the game with an ordinary quantum prover.
No postprocessing is encoded in the prover's initial state or gates. -/
def probability (event : (X → Y) → Output X Y W → Prop) : ℝ :=
  𝔼 f : X → Y, measureProb (A.run addStep f) (Finset.univ.filter (event f))

open Classical in
theorem bound (w0 : W) (unit : ‖A.init‖ = 1) (pos : 0 < q)
    (loss : List (X × Y) → Prop) :
    probability A (fun h a => loss (padded start A.queries ask h a (q-(A.queries+2)))) ≤
    𝔼 h : X → Y, measureProb
      ((program (keep A) start w0 (gates start w0 A unit fits ask)).runAt addStep h q)
      (Finset.univ.filter fun z => loss (List.ofFn fun j => saved pos j z)) := by
  apply Finset.expect_le_expect
  intro f _
  apply transfer
  intro a bad
  rwa [aligned]


end
end ReplayProbability
