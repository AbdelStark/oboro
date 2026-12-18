import PackingWire

/-! A lower bound on the cursor of the actual OBIC decoder. -/
namespace PackingCost
open PackingWire
noncomputable section

set_option maxHeartbeats 800000
set_option maxRecDepth 8192

variable {α β : Type} {k n : Nat} {s t : Cursor}

def Cost (p : Read α) (n : Nat) (Q : α → Prop := fun _ => True) : Prop :=
  ∀ ⦃s t : Cursor⦄ ⦃x : α⦄, p.run s = some (x,t) → s.offset+n ≤ t.offset ∧ Q x

private theorem quiet (x : α) {P : α → Prop} (h : P x) : Cost (pure x) 0 P := by
  intro s t y run
  change some (x,s) = some (y,t) at run
  cases run
  exact ⟨Nat.le_refl _,h⟩

private theorem gate (p : Prop) [Decidable p] : Cost (guard p : Read Unit) 0 := by
  unfold guard
  split
  · exact quiet () (P := fun _ => True) trivial
  · intro s t y run
    change none = some (y,t) at run
    cases run

private theorem join {p : Read α} {f : α → Read β} {Q : β → Prop}
    (a : Cost p k) (b : ∀ x, Cost (f x) n Q) :
    Cost (p >>= f) (k+n) Q := by
  intro s t y run
  rw [StateT.run_bind] at run
  obtain ⟨⟨x,u⟩,hp,hf⟩ := Option.bind_eq_some_iff.mp run
  obtain ⟨bound,ok⟩ := b x hf
  change u.offset+n ≤ t.offset at bound
  have := (a hp).1
  exact ⟨by omega,ok⟩

private theorem before {p : Read α} {f : α → Read β} {Q : β → Prop}
    (a : Cost p 0) (b : ∀ x, Cost (f x) n Q) :
    Cost (p >>= f) n Q := by
  simpa only [Nat.zero_add] using join a b

private theorem after {p : Read α} {f : α → Read β} {Q : β → Prop}
    (a : Cost p n) (b : ∀ x, Cost (f x) 0 Q) : Cost (p >>= f) n Q :=
  join a b

private theorem relax {p : Read α} (a : Cost p n) (h : k ≤ n := by omega) : Cost p k :=
  fun _ _ _ run => ⟨Nat.le_trans (Nat.add_le_add_left h _) (a run).1,trivial⟩

private theorem raw (n : Nat) : Cost (bits n) n := by
  intro s t x h
  simp only [bits,StateT.run_bind,StateT.run_get,pure_bind] at h
  obtain ⟨_,_,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨_,_,h⟩ := Option.bind_eq_some_iff.mp h
  change some (_, { s with offset := s.offset+n }) = some (x,t) at h
  cases h
  exact ⟨Nat.le_refl _,trivial⟩

private def Next (x : ForInStep α) := ∃ y, x = .yield y

private theorem loopList {xs : List α} {x : β} {f : α → β → Read (ForInStep β)}
    (hf : ∀ i y, Cost (f i y) n Next) :
    Cost (forIn xs x f) (xs.length*n) := by
  induction xs generalizing x with
  | nil => rw [List.forIn_nil,List.length_nil,Nat.zero_mul]; exact quiet _ trivial
  | cons i xs ih =>
    intro s t v h
    rw [List.forIn_cons,StateT.run_bind] at h
    obtain ⟨⟨z,u⟩,a,b⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨bound,y,rfl⟩ := hf i x a
    have : u.offset + xs.length*n ≤ t.offset := (ih (x := y) b).1
    rw [List.length_cons,Nat.succ_mul]
    exact ⟨by omega,trivial⟩

private theorem ranged {x : α} {f : Nat → α → Read (ForInStep α)}
    (hf : ∀ i y, Cost (f i y) n Next) :
    Cost (forIn [:k] x f) (k*n) := by
  rw [Std.Legacy.Range.forIn_eq_forIn_range']
  simpa only [List.length_range',Std.Legacy.Range.size,Nat.add_sub_cancel,
    Nat.div_one,Nat.sub_zero] using loopList (xs := List.range' 0 k 1) (x := x) hf

private theorem loopZero {xs : List α} {x : β} {f : α → β → Read (ForInStep β)}
    (hf : ∀ i y, Cost (f i y) 0) : Cost (forIn xs x f) 0 := by
  induction xs generalizing x with
  | nil => rw [List.forIn_nil]; exact quiet _ trivial
  | cons i xs ih =>
    rw [List.forIn_cons]
    refine before (hf _ _) ?_
    rintro (_|_)
    · exact quiet _ trivial
    · exact ih

private theorem zeroRange {x : α} {f : Nat → α → Read (ForInStep α)}
    (hf : ∀ i y, Cost (f i y) 0) : Cost (forIn [:k] x f) 0 := by
  rw [Std.Legacy.Range.forIn_eq_forIn_range']
  exact loopZero hf

private theorem zeroArray {xs : Array α} {x : β} {f : α → β → Read (ForInStep β)}
    (hf : ∀ i y, Cost (f i y) 0) : Cost (forIn xs x f) 0 := by
  rw [← Array.forIn_toList]
  exact loopZero hf

private theorem noChange : Cost (get : Read Cursor) 0 := by
  intro s t x h
  change some (s,s) = some (x,t) at h
  cases h
  exact ⟨Nat.le_refl _,trivial⟩

private theorem pad : Cost align 0 := by
  unfold align
  exact before noChange (fun _ => before (relax (raw _)) (fun _ => gate _))

private theorem fixedBits (n width : Nat) (minimal : Bool) : Cost (fixed n width minimal) 0 := by
  unfold fixed
  refine before (gate _) fun _ => ?_
  split
  · exact quiet _ trivial
  · refine before (zeroRange (fun _ _ => before (relax (raw _)) (fun _ => quiet _ trivial))) ?_
    intro z
    refine before pad fun _ => ?_
    split
    · exact before (gate _) (fun _ => quiet _ trivial)
    · exact quiet _ trivial

private theorem unaryCost : Cost unary 0 := by
  unfold unary
  refine before (zeroRange ?_) ?_
  · intro i x
    refine before (relax (raw _)) fun _ => ?_
    split <;> exact quiet _ trivial
  · rintro ⟨_|x,u⟩ <;> exact quiet _ trivial

private theorem extended (ls js : Array Nat) (k w base : Nat) :
    Cost (extend ls js k w base) 0 := by
  unfold extend
  refine before (gate _) fun _ => before (fixedBits _ _ _) fun _ => ?_
  exact before (zeroRange (fun _ _ =>
    before (gate _) (fun _ => before (gate _) (fun _ => quiet _ trivial)))) (fun _ => quiet _ trivial)

private theorem tag (n : Nat) : Cost (column n) 8 := by
  unfold column
  refine before (gate _) fun _ => after (raw 8) fun tag => before (gate _) fun _ => ?_
  split
  · exact fixedBits _ _ _
  · dsimp only
    split
    · split
      · refine before (relax (raw _)) fun _ => before (relax (raw _)) fun _ =>
          before (fixedBits _ _ _) fun _ => ?_
        refine before (gate _) fun _ => before (zeroRange ?_)
            (fun _ => before (gate _) (fun _ => extended _ _ _ _ _))
        intro i a
        refine before (relax (raw _)) fun _ => ?_
        split
        · exact before (gate _) (fun _ => quiet _ trivial)
        · exact quiet _ trivial
      · refine before (quiet 0 trivial) fun _ => before (relax (raw _)) fun _ =>
          before (fixedBits _ _ _) fun _ => ?_
        refine before (zeroRange ?_) fun _ => before pad fun _ =>
            before (gate _) fun _ => before (gate _) fun _ => extended _ _ _ _ _
        intro i a
        refine before (relax (raw _)) fun _ => ?_
        split <;> exact quiet _ trivial
    · refine before (fixedBits _ _ _) fun _ => before (zeroRange ?_) ?_
      · intro i a
        refine before unaryCost fun _ => ?_
        split
        · exact quiet _ trivial
        · exact before (gate _) (fun _ => quiet _ trivial)
      · intro x
        refine before pad fun _ => ?_
        split
        · exact quiet _ trivial
        · exact before (relax (raw _)) (fun _ => extended _ _ _ _ _)

private theorem table (rows width : Nat) :
    Cost (matrix rows width) (((rows+255)/256)*(width*8)) := by
  unfold matrix
  refine before (gate _) fun _ => ?_
  refine after (ranged ?_) (fun _ => quiet _ trivial)
  intro block cells
  refine after (ranged ?_) (fun _ => quiet _ ⟨_,rfl⟩)
  intro col partials
  refine after (tag _) fun _ => ?_
  exact before (zeroRange (fun _ _ => quiet _ trivial)) (fun _ => quiet _ ⟨_,rfl⟩)

private theorem rowRanks (rows : Nat) : Cost (position rows) ((rows/256)*8) := by
  unfold position
  refine after (relax (table _ _) (by omega)) fun _ => ?_
  refine before (zeroArray ?_) fun _ => before (zeroRange ?_) (fun _ => quiet _ trivial)
  · intro j a
    exact before (gate _) (fun _ => quiet _ trivial)
  · intro i a
    refine before (relax (raw _)) fun _ => before (gate _) fun _ => before (gate _) fun _ =>
       before (gate _) fun _ => before (relax (table _ _)) fun _ => ?_
    exact quiet _ trivial

private theorem room {p : Read α} {x : α} {wire : ByteArray} {rows : Nat}
    (used : t.offset = 8*wire.size)
    (ok : p.run ⟨wire,0⟩ = some (x,t))
    (cost : Cost p (32+(32+(64+n*(rows/256*8))))) :
    8*(16+n*(rows/256)) ≤ 8*wire.size := by
  have bound : 0+(32+(32+(64+n*(rows/256*8)))) ≤ t.offset := (cost ok).1
  rw [← Nat.mul_assoc n (rows/256) 8, Nat.mul_comm _ 8] at bound
  omega

/-- Count only the header and rank tags. There is no assumption on
which packing modes succeed, or on how many groups they encode. -/
theorem frame_lower {wire : ByteArray} {rows : Nat} {xs : Array Position}
    (ok : frame rows n wire = some xs) :
    8*(16+n*(rows/256)) ≤ 8*wire.size := by
  unfold frame at ok
  obtain ⟨_,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨ys,u⟩,run,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,h,_⟩ := Option.bind_eq_some_iff.mp ok
  have last : u.offset = 8*wire.size := by
    by_cases v : u.offset = 8*wire.size
    · exact v
    · simp [guard,v] at h
  refine room last run ?_
  refine join (raw 32) fun _ => before (gate _) fun _ => ?_
  refine join (raw 32) fun _ => before (gate _) fun _ => ?_
  refine join (raw 64) fun _ => before (gate _) fun _ => ?_
  refine after (ranged ?_) (fun _ => quiet _ trivial)
  exact fun _ _ => after (rowRanks rows) fun _ => quiet _ ⟨_,rfl⟩

end
end PackingCost
