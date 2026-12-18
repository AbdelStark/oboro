import WordRange

/-! Follow all four OBPC column branches from successful reads to the
unsigned 32-bit bound needed for the signed visitor. -/
namespace ColumnRange
open PackingWire PatchWords WordRange
section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192

variable {n k i : Nat} {ix : Array Nat}

theorem push (order : Ordered ix) (fresh : ∀ r, r < ix.size → value ix r < i) :
    Ordered (ix.push i) := by
  intro a b lt pos
  rw [Array.size_push] at pos
  rw [RiceColumn.left a (by omega)]
  by_cases h : b = ix.size
  · rw [h,RiceColumn.last]
    exact fresh a (by omega)
  · rw [RiceColumn.left b (by omega)]
    exact order a b lt (by omega)

theorem sparse {p : Nat} (order : Ordered ix) (last : ix.back? = some p)
    (lt : p < i) : Ordered (ix.push i) := by
  apply push order
  intro r pos
  have cap : ix.size-1 < ix.size := by omega
  have h : value ix (ix.size-1) = p := by
    rw [value,← Array.back?_eq_getElem?,last]
    rfl
  by_cases eq : r = ix.size-1
  · rwa [eq,h]
  · have := order r (ix.size-1) (by omega) cap
    omega

def Selected (i : Nat) (ix : Array Nat) :=
  Ordered ix ∧ ∀ r, r < ix.size → value ix r < i

theorem bit (h : Selected i ix) : Selected (i+1) (ix.push i) := by
  refine ⟨push h.1 h.2,?_⟩
  intro r pos
  rw [Array.size_push] at pos
  by_cases eq : r = ix.size
  · rw [eq,RiceColumn.last]
    exact Nat.lt_succ_self _
  · rw [RiceColumn.left r (by omega)]
    exact Nat.lt_succ_of_lt (h.2 r (by omega))

theorem words (n : Nat) : Gives (column n) (fun a => Bounded a 32) := by
  unfold column
  refine skip fun _ => skip fun tag => thenDo (gate _) fun _ cap => ?_
  split
  · rename_i width
    intro s t x h
    exact widen (lowBits n tag true h).2 width
  · dsimp only
    split
    · split
      · refine skip fun _ => skip fun _ => thenDo (lowBits _ _ _) fun lows low => ?_
        refine skip fun _ => thenDo (loop (fun _ => Ordered) (by simp [Ordered]) ?_) ?_
        · intro _ a _ order
          refine skip fun j => ?_
          split
          · rename_i p last
            exact thenDo (gate _) fun _ lt => ret _ ⟨_,rfl,sparse order last lt⟩
          · rename_i empty
            have last : a.back? = none := by
              cases eq : a.back? with
              | none => rfl
              | some p => exact False.elim (empty p eq)
            have := Array.back?_eq_none_iff.mp last
            subst a
            exact ret _ ⟨_,rfl,push order (by simp)⟩
        · intro a order
          refine skip fun _ => extended (widen low.2 ?_) order (fun i _ => atAny low.2 _) _ _
          omega
      · refine skip fun _ => skip fun _ => thenDo (lowBits _ _ _) fun lows low => ?_
        refine thenDo (loop Selected (by simp [Selected,Ordered]) ?_) ?_
        · intro i a _ h
          refine skip fun _ => ?_
          split
          · exact ret _ ⟨_,rfl,bit h⟩
          · exact ret _ ⟨_,rfl,h.1,fun j pos => Nat.lt_succ_of_lt (h.2 j pos)⟩
        · intro a ok
          refine skip fun _ => skip fun _ => skip fun _ =>
            extended (widen low.2 ?_) ok.1 (fun i _ => atAny low.2 _) _ _
          omega
    · have small : tag-97 ≤ 31 := by omega
      refine thenDo (lowBits _ _ _) fun lows low =>
        thenDo (loop (RiceColumn.Ready (tag-97) n)
          (RiceColumn.init small low.1 low.2) ?_) ?_
      · intro i x pos prior
        refine skip fun q => ?_
        split
        · exact ret _ ⟨_,rfl,RiceColumn.escape prior pos⟩
        · rename_i plain
          refine thenDo (gate _) fun _ small => ?_
          rw [PatchWords.join (prior.next i (Nat.le_refl _) pos)]
          have next := RiceColumn.normal prior plain small
          rw [RiceColumn.step,ite_eq_right plain] at next
          exact ret _ ⟨_,rfl,next⟩
      · intro x ready
        refine skip fun _ => ?_
        split
        · exact ret _ ready.words
        · exact skip fun _ => extended ready.words ready.ordered ready.bare _ _


end
end ColumnRange
