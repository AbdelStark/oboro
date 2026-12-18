import BlockMatrix

/-! Successful bit reads bound the low words. An ordered exception
list lets each unpatched low receive at most one checked high part. -/
namespace WordRange
open PackingWire PatchWords
section
set_option maxHeartbeats 600000
set_option maxRecDepth 8192

variable {α β : Type} {n i k w base : Nat} {s t : Cursor}
  {lows ix out : Array Nat}

def Gives (p : Read α) (P : α → Prop) : Prop :=
  ∀ ⦃s t : Cursor⦄ ⦃x⦄, p.run s = some (x,t) → P x

theorem ret (x : α) {P : α → Prop} (h : P x) : Gives (pure x) P := by
  intro s t v read
  cases show some (x,s) = some (v,t) from read
  exact h

theorem thenDo {p : Read α} {f : α → Read β} {P : α → Prop} {Q : β → Prop}
    (a : Gives p P) (next : ∀ x, P x → Gives (f x) Q) : Gives (p >>= f) Q := by
  intro s t v read
  rw [StateT.run_bind] at read
  obtain ⟨⟨x,u⟩,hp,hf⟩ := Option.bind_eq_some_iff.mp read
  exact next x (a hp) hf

theorem skip {p : Read α} {f : α → Read β} {Q : β → Prop}
    (b : ∀ x, Gives (f x) Q) : Gives (p >>= f) Q :=
  thenDo (P := fun _ => True) (by intro _ _ _ _; trivial) fun x _ => b x

theorem gate (p : Prop) [Decidable p] : Gives (guard p : Read Unit) (fun _ => p) := by
  intro s t v read
  by_cases h : p
  · exact h
  · simp [guard,h] at read
    cases show none = some (v,t) from read

theorem bitWidth (n : Nat) : Gives (bits n) (· < 2^n) := by
  intro s t x h
  simp only [bits,StateT.run_bind,StateT.run_get,pure_bind] at h
  obtain ⟨_,_,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨_,_,h⟩ := Option.bind_eq_some_iff.mp h
  change some (_, { s with offset := s.offset+n }) = some (x,t) at h
  cases h
  rw [Nat.shiftLeft_eq,Nat.one_mul]
  exact Nat.mod_lt _ (Nat.pow_pos (by decide))

private theorem walk {a : α} {f : Nat → α → Read (ForInStep α)} {cnt : Nat}
    (P : Nat → α → Prop) (start : P i a) (len : i+cnt = n)
    (step : ∀ j x, j < n → P j x →
      Gives (f j x) (fun r => ∃ y, r = .yield y ∧ P (j+1) y)) :
    Gives (forIn (List.range' i cnt) a f) (P n) := by
  induction cnt generalizing i a with
  | zero =>
    rw [List.range'_zero,List.forIn_nil]
    exact ret _ (len ▸ start)
  | succ cnt ih =>
    rw [List.range'_succ,List.forIn_cons]
    refine thenDo (step i a (by omega) start) ?_
    rintro _ ⟨y,rfl,good⟩
    exact ih good (by omega)

theorem loop {a : α} {f : Nat → α → Read (ForInStep α)}
    (P : Nat → α → Prop) (start : P 0 a)
    (step : ∀ j x, j < n → P j x →
      Gives (f j x) (fun r => ∃ y, r = .yield y ∧ P (j+1) y)) :
    Gives (forIn [:n] a f) (P n) := by
  rw [Std.Legacy.Range.forIn_eq_forIn_range']
  simpa only [Std.Legacy.Range.size,Nat.add_sub_cancel,Nat.div_one,Nat.sub_zero] using
    walk P start (Nat.zero_add n) step

theorem lowBits (n k : Nat) (minimal : Bool) :
    Gives (fixed n k minimal) (fun a => a.size = n ∧ Bounded a k) := by
  unfold fixed
  refine skip fun _ => ?_
  split
  · refine ret _ ⟨Array.size_replicate,?_⟩
    intro i hi
    simp only [value,Array.getElem?_replicate]
    split <;> exact Nat.pow_pos (by decide)
  · refine thenDo (loop (fun i (x : Array Nat × Nat) => x.1.size = i ∧ Bounded x.1 k)
        ⟨rfl,by simp [Bounded]⟩ ?_) ?_
    · intro i x _ h
      refine thenDo (bitWidth _) fun v small => ret _ ⟨_,rfl,?_,?_⟩
      · simp [h.1]
      intro j pos
      simp only [value,Array.getElem?_push]
      split
      · exact small
      · exact h.2 j (by simp only [Array.size_push] at pos; omega)
    · intro y good
      refine skip fun _ => ?_
      split
      · exact skip fun _ => ret _ good
      · exact ret _ good

def Ordered (ix : Array Nat) :=
  ∀ i j, i < j → j < ix.size → value ix i < value ix j

theorem atAny (h : Bounded lows k) (j : Nat) : value lows j < 2^k := by
  by_cases pos : j < lows.size
  · exact h j pos
  · rw [value,Array.getElem?_eq_none (by omega)]
    exact Nat.pow_pos (by decide)

theorem extended (safe : Bounded lows 32) (order : Ordered ix)
    (bare : ∀ j, j < ix.size → value lows (value ix j) < 2^k) (w base : Nat) :
    Gives (extend lows ix k w base) (fun a => Bounded a 32) := by
  unfold extend
  refine skip fun _ => skip fun high => ?_
  refine thenDo (loop (fun i a => Bounded a 32 ∧
      ∀ j, i ≤ j → j < ix.size → value a (value ix j) < 2^k)
      ⟨safe,fun j _ => bare j⟩ ?_) (fun x hx => ret x hx.1)
  intro i x pos prior
  refine skip fun _ => thenDo (gate _) fun _ ok => ?_
  have idx : ix[i]?.getD lows.size = value ix i := by
    rw [value,Array.getElem?_eq_getElem pos]
    rfl
  dsimp only
  rw [idx,PatchWords.join (prior.2 i (Nat.le_refl _) pos)]
  refine ret _ ⟨_,rfl,bounded_or prior.1 ok _,?_⟩
  intro j hj room
  have ne := Nat.ne_of_lt (order i j (by omega) room)
  rw [value,Array.getElem?_modify,ite_eq_right ne]
  exact prior.2 j (by omega) room


end
end WordRange
