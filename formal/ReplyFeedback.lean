import EmbeddingPaths
import GroupReplay

/-! Indexed public greedy feedback from the actual checked token pairs.
The prompt is split into all earlier tokens and its last position. -/
namespace ReplyFeedback
open HashDependencies
open CausalEvaluation (Failure)
open JointInputs (History)
open EmbeddingPaths (Row Checked Registered)
open GroupReplay (given complete Groups Stripe)
noncomputable section
set_option maxHeartbeats 650000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {R H : Type} {db tape : History} {root : Digest} {w : ℕ → Row}
variable {src : IndexedParser.SourceId} {f : DecodedProjection.DecodeTile}

def Feedback (winner : R → ℕ) (pre : List ℕ) (last : ℕ) (ids : List ℕ) (rs : List R) :=
  ∀ i (hi : i < rs.length), i < (pre ++ last::ids).dropLast.length ∧
    (pre.length + 1 ≤ i + 1 → (pre ++ last::ids)[i+1]? = some (winner rs[i]))

/-- Use all the checks starting at the last prompt position. -/
theorem winners {winner : R → ℕ} {pre ids : List ℕ} {last : ℕ} {rs : List R}
    (size : rs.length = pre.length + ids.length) (ok : Feedback winner pre last ids rs) :
    ids = (rs.drop pre.length).map winner := by
  refine List.ext_getElem (by simp only [List.length_map,List.length_drop,size]; omega) ?_
  intro j hj _
  have check := (ok (pre.length + j) (by omega)).2 (by omega)
  rw [List.getElem?_append_right (by omega),show pre.length + j + 1 - pre.length = j+1 by omega,
      List.getElem?_cons_succ,List.getElem?_eq_getElem hj] at check
  rw [List.getElem_map,List.getElem_drop]
  exact Option.some.inj check

theorem nextInputs (feed : R → R) (x : R) (results : List R) :
    given feed x results = (x::results.map feed).dropLast := by
  induction results generalizing x with
  | nil => simp [given]
  | cons y ys ih => rw [given,ih,List.map_cons,List.dropLast_cons_of_ne_nil (l := feed y :: ys.map feed) (by simp)]

def start (init : ℕ → Row → R) (w : ℕ → Row) (i : ℕ) := init i (w i)

theorem rows {tokens : List ℕ} {words : List Row} (init : ℕ → Row → R)
    (clean : ¬ AuthenticatedGraph.Broken db)
    (weights : Registered db root w)
    (read : List.Forall₂ (Checked db root) tokens words) :
    List.zipWith init tokens words = tokens.map (start init w) := by
  rw [EmbeddingPaths.inputs clean weights read,List.zipWith_map_right,List.zipWith_self]
  rfl

theorem consumed (enter : ℕ → R) (winner : R → ℕ) (pre : List ℕ) (last : ℕ) (rs : List R) :
    (pre ++ last::rs.map winner).dropLast.map enter =
      pre.map enter ++ given (enter ∘ winner) (enter last) rs := by
  rw [List.dropLast_append_of_ne_nil (by simp),List.map_append,List.map_dropLast,
    List.map_cons,List.map_map,nextInputs]

variable {ids pre : List ℕ} {last : ℕ} {input output : List (List R)} {words : List Row}
    {steps : List (Stripe R H)} {hs ts : List H} {winner : R → ℕ}

theorem verified (safe : ¬ Failure src f tape db)
    (clean : ¬ AuthenticatedGraph.Broken db)
    (weights : Registered db root w)
    (read : List.Forall₂ (Checked db root) (pre ++ last::ids).dropLast words)
    (init : ℕ → Row → R)
    (beginRows : input.flatten = List.zipWith init (pre ++ last::ids).dropLast words)
    (run : Groups src f tape db steps hs input output ts)
    (size : output.flatten.length = pre.length + ids.length)
    (ok : Feedback winner pre last ids output.flatten) :
    ids = (output.flatten.drop pre.length).map winner ∧
    complete steps (start init w ∘ winner) hs (pre.map (start init w))
      (start init w last) ids.length = some (output.flatten,ts) := by
  have eq := winners size ok
  refine ⟨eq,?_⟩
  have count : ids.length = (output.flatten.drop pre.length).length :=
    by simp only [List.length_drop,size]; omega
  rw [count]
  have preLen : (output.flatten.take pre.length).length = (pre.map (start init w)).length := by
    simp only [List.length_take,List.length_map,size]
    omega
  refine GroupReplay.matched safe run _ _ _ _ _ ?_ ?_ preLen
  · rw [beginRows,rows init clean weights read,eq,consumed]
  · exact (List.take_append_drop _ _).symm

open LoggedOracle (Inputs saved firstSlot)
open OracleAddress (retained)

variable {W : Type}

/-- Outside the one event charged in AuthenticatedGraph.bound this
holds for every registered source and every accepted reply on the tape. -/
theorem release (a : Inputs W)
    (log : tape = List.ofFn fun i => saved firstSlot.isLt i a)
    (records : db = retained (saved firstSlot.isLt) firstSlot a)
    (good : ¬ AuthenticatedGraph.win src f a)
    (weights : Registered db root w)
    (read : List.Forall₂ (Checked db root) (pre ++ last::ids).dropLast words)
    (init : ℕ → Row → R)
    (beginRows : input.flatten = List.zipWith init (pre ++ last::ids).dropLast words)
    (run : Groups src f tape db steps hs input output ts)
    (size : output.flatten.length = pre.length + ids.length)
    (ok : Feedback winner pre last ids output.flatten) :
    (∀ v xs ys, EmbeddingPaths.Pin tape v xs → EmbeddingPaths.Pin tape v ys → xs = ys) ∧
    ids = (output.flatten.drop pre.length).map winner ∧
    complete steps (start init w ∘ winner) hs (pre.map (start init w))
      (start init w last) ids.length = some (output.flatten,ts) := by
  subst tape
  subst db
  refine ⟨fun _ _ _ l r => EmbeddingPaths.pinned (fun h => good (.inl h)) l r,?_⟩
  exact verified (fun h => good (.inr (.inr h))) (fun h => good (.inr (.inl h)))
    weights read init beginRows run size ok


end
end ReplyFeedback
