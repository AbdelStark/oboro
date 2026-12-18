import ColumnRange
import VisitorFolds

/-! A successful matrix trace supplies the signed range of every
visitor entry without a separate array of native words. -/
namespace VisitRange
open PackingWire BlockMatrix GroupVisits ReceiverPosition
noncomputable section
set_option maxHeartbeats 550000
set_option maxRecDepth 8192

variable {n w h i c r : Nat} {s t : Cursor} {x y : Array Int}

def Fits (x : Array Int) := ∀ a ∈ x, -(2^31) ≤ a ∧ a < 2^31

theorem written (old : Fits x) (word : Nat) (small : word < 2^32) (atRow : Nat) :
    Fits (x.setIfInBounds atRow (signed word)) := by
  intro a hit
  obtain ⟨j,hj⟩ := Array.getElem?_of_mem hit
  rw [Array.getElem?_setIfInBounds] at hj
  split at hj
  · split at hj
    · cases hj
      exact signed_range _ small
    · cases hj
  · exact old a (Array.mem_iff_getElem?.mpr ⟨j,hj⟩)

theorem stride {z : Array Nat} (old : Fits x) (fit : PatchWords.Bounded z 32) :
    Fits (store h w c z n i x) := by
  induction n generalizing i x with
  | zero => exact old
  | succ n ih =>
    rw [store]
    exact ih (written old _ (WordRange.atAny fit i) _)

theorem columns (tr : Columns r w h c n s x t y) (old : Fits x) : Fits y := by
  induction tr with
  | stop => exact old
  | next read _ _ ih => exact ih (stride old (ColumnRange.words _ read))

theorem blocks (tr : Blocks r w h n s x t y) (old : Fits x) : Fits y := by
  induction tr with
  | stop => exact old
  | next first _ ih => exact ih (columns first old)

theorem matrix (data : unpack n w s t y) : Fits y := by
  refine blocks data ?_
  intro a hit
  rw [(Array.mem_replicate.mp hit).2]
  decide

theorem restore (ok : Fits y) : y = (y.map Int32.ofInt).map Int32.toInt := by
  rw [Array.map_map]
  symm
  refine (Array.map_congr_left (g := id) ?_).trans (Array.map_id _)
  intro a hit
  exact Int32.toInt_ofInt_of_le (ok a hit).1 (ok a hit).2

theorem visits {xs : MemberScan.Members} {prev : Previous} {seen : List Nat}
    {vs : List Visit} (read : Visits xs w i prev seen s vs t) :
    ∀ v ∈ vs, Fits v.data := by
  induction read with
  | stop => simp
  | more _ _ _ _ _ _ _ data _ ih =>
    intro v hit
    rcases List.mem_cons.mp hit with rfl | later
    · exact matrix data
    · exact ih v later

theorem recorded {xs : MemberScan.Members} {prev : Previous} {seen : List Nat}
    {z : Record} (read : Visits xs w i prev seen s z.visits t) :
    VisitorFolds.Native z :=
  fun v hit => ⟨_,restore (visits read v hit)⟩


end
end VisitRange
