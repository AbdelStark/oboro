import UnpackTrace

/-! The variable-length part of a Rice column consumes a stop bit
after up to seven zeros, or eight zeros for an escape. -/
namespace RiceWindow
open PackingWire BitWindow
section
set_option maxHeartbeats 550000
set_option maxRecDepth 8192

variable {b : ByteArray} {o n v p i j k d q : Nat}


/-- The machine counts all 64 bits for a zero word. -/
def zeros (v : Nat) := if v = 0 then 64 else v.trailingZeros

def used (q : Nat) := if q = 8 then 8 else q+1

theorem first (h : i < zeros v) : v.testBit i = false := by
  by_cases hv : v = 0
  · simp [hv]
  simp only [zeros,hv,ite_false] at h
  induction i using Nat.strongRecOn with
  | ind i ih =>
    cases hc : v.testBit i with
    | false => rfl
    | true =>
      have e := Nat.trailingZeros_eq_of_testBit hc (fun j lt => ih j lt (by omega))
      omega

structure Code (b : ByteArray) (o q : Nat) : Prop where
  cap : q ≤ 8
  room : o + used q ≤ 8*b.size
  skip : ∀ i, i < q → bit b (o+i) = false
  last : q < 8 → bit b (o+q) = true

theorem word (h : Reads b o n v) (room : used (min (zeros v) 8) ≤ n) :
    Code b o (min (zeros v) 8) := by
  refine ⟨by omega,by have := h.room; omega,?_,?_⟩
  · intro j lt
    unfold used at room
    split at room <;> rw [← h.atBit j (by omega), first (by omega)]
  · intro lt
    rw [Nat.min_eq_left (by omega)]
    unfold used at room
    have e : v ≠ 0 := by
      intro hv
      simp [zeros,hv] at lt
    rw [← h.atBit (zeros v) (by split at room <;> omega)]
    simpa [zeros,e] using Nat.testBit_trailingZeros e

theorem one (room : o+1 ≤ 8*b.size) (a : Bool) (atO : bit b o = a) :
    (bits 1).run ⟨b,o⟩ = some (a.toNat,⟨b,o+1⟩) := by
  apply (read_iff (s := ⟨b,o⟩)).mpr
  refine ⟨room,by cases a <;> decide,?_⟩
  intro j hj
  have : j = 0 := by omega
  subst j
  change a.toNat.testBit 0 = bit b o
  rw [atO]
  cases a <;> rfl

abbrev Step := Option Nat × Unit
def take (j : Nat) (_ : Step) : Read (ForInStep Step) := do
  if (← bits 1) = 1 then return .done (some j,())
  else return .yield (none,())

def result (q : Nat) : Step := (if q < 8 then some q else none,())

theorem walk (c : Code b o q) (start : i ≤ q) (count : i+n = 8) :
    (forIn (List.range' i n) (none,()) take).run ⟨b,o+i⟩ =
      some (result q,⟨b,o+used q⟩) := by
  have cap := c.cap
  have room := c.room
  induction n generalizing i with
  | zero =>
    have : i = 8 := by omega
    have eq : q = 8 := by omega
    subst i q
    rw [List.range'_zero,List.forIn_nil]
    rfl
  | succ n ih =>
    rw [List.range'_succ,List.forIn_cons,StateT.run_bind]
    rcases Nat.eq_or_lt_of_le start with eq|lt
    · subst i
      have h : q < 8 := by omega
      have u : used q = q+1 := by simp [used,show q ≠ 8 by omega]
      rw [u] at room ⊢
      have rd := one (o := o+q) room true (c.last h)
      have done : (take q (none,())).run ⟨b,o+q⟩ =
          some (.done (some q,()),⟨b,o+(q+1)⟩) := by
        simp [take,StateT.run_bind,rd,Nat.add_assoc]
      rw [done]
      simp [result,h]
    · have rd := one (b := b) (o := o+i)
        (by unfold used at room; split at room <;> omega) false (c.skip _ lt)
      have next : (take i (none,())).run ⟨b,o+i⟩ =
          some (.yield (none,()),⟨b,o+(i+1)⟩) := by
        simp [take,StateT.run_bind,rd,Nat.add_assoc]
      rw [next]
      exact ih lt (by omega)

theorem parse (c : Code b o q) :
    unary.run ⟨b,o⟩ = some (q,⟨b,o+used q⟩) := by
  unfold unary
  rw [Std.Legacy.Range.forIn_eq_forIn_range',StateT.run_bind]
  have h := walk (n := 8) (i := 0) c (by omega) rfl
  change ((forIn (List.range' 0 8) (none,()) take).run ⟨b,o⟩).bind _ = _
  simp only [Nat.add_zero] at h
  rw [h]
  rcases Nat.lt_or_eq_of_le c.cap with lt|rfl
  · simp [result,lt]
  · rfl

/-- The buffered interval starts at the next unread bit. Its end
can be past the end of the current column. It never advances the
semantic cursor on refill alone. -/
structure Buffer (b : ByteArray) (o n p v : Nat) : Prop where
  endAt : o+n = 8*p
  space : n ≤ 64
  read : Reads b o n v

theorem init (room : p ≤ b.size) : Buffer b (8*p) 0 p 0 :=
  ⟨rfl,by decide,BitWindow.empty (by omega)⟩

theorem fits (h : Buffer b o n p v) : v < 2^64 :=
  Nat.lt_of_lt_of_le h.read.fits (Nat.pow_le_pow_right (by decide) h.space)

theorem reload (room : o/8+8 ≤ b.size) :
    Buffer b o (64-o%8) (o/8+8) (little b (o/8) 8 >>> (o%8)) := by
  have x := rest (little_reads (o/8) room) (k := o%8) (by omega)
  rw [show 8*(o/8)+o%8 = o by omega] at x
  exact ⟨by omega,by omega,x⟩

theorem refill (h : Buffer b o n p v) (low : n < 8) (room : p+k ≤ b.size)
    (bytes : k = 1 ∨ k = 4) :
    Buffer b o (n+8*k) (p+k) (v ||| (little b p k <<< n)) := by
  have h' := little_reads p room
  rw [← h.endAt] at h'
  exact ⟨by have := h.endAt; omega,by omega,merge h.read h'⟩

theorem consume (h : Buffer b o n p v) (which : q = min (zeros v) 8)
    (can : used q ≤ n) : Code b o q ∧ Buffer b (o+used q) (n-used q) p (v >>> used q) := by
  subst q
  exact ⟨word h.read can,by have := h.endAt; omega,by have := h.space; omega,
    rest h.read can⟩

theorem aligned (room : o ≤ 8*b.size) (padOk : o%8 = 0 ∨
    ((b.data[o/8]?.getD 0).toNat >>> (o%8)) = 0) :
    PackingWire.align.run ⟨b,o⟩ = some ((),⟨b,8*((o+7)/8)⟩) := by
  rw [show 8*((o+7)/8) = o+FixedPacking.pad o by unfold FixedPacking.pad; omega]
  apply FixedPacking.align_run
  by_cases zero : o%8 = 0
  · rw [FixedPacking.pad,zero]
    exact BitWindow.empty room
  have lt : o/8 < b.data.size := by change o/8 < b.size; omega
  have h := rest (byte (b := b) lt) (k := o%8) (by omega)
  have p := padOk.resolve_left zero
  rw [Array.getElem?_eq_getElem lt] at p
  rw [show 8*(o/8)+o%8 = o by omega,show 8-o%8 = FixedPacking.pad o by
    unfold FixedPacking.pad; omega] at h
  change b[o/8].toNat >>> (o%8) = 0 at p
  rw [p] at h
  exact h

/-- Successful machine actions. A short read can fall back to
one byte when a word would cross the end of the available slice. -/
inductive Scan (b : ByteArray) : Nat → Nat → Nat → Nat → List Nat → Nat → Prop where
  | endAt {o n p v : Nat} : Scan b o n p v [] o
  | wide {o n p v e : Nat} {qs : List Nat} (need : n < 8) (room : o/8+8 ≤ b.size)
      (next : Scan b o (64-o%8) (o/8+8) (little b (o/8) 8 >>> (o%8)) qs e) :
      Scan b o n p v qs e
  | append {o n p v e k : Nat} {qs : List Nat} (need : n < 8) (room : p+k ≤ b.size)
      (width : k = 1 ∨ k = 4)
      (next : Scan b o (n+8*k) (p+k) (v ||| (little b p k <<< n)) qs e) :
      Scan b o n p v qs e
  | emit {o n p v e q : Nat} {qs : List Nat} (which : q = min (zeros v) 8) (room : used q ≤ n)
      (next : Scan b (o+used q) (n-used q) p (v >>> used q) qs e) :
      Scan b o n p v (q::qs) e

/-- Each machine output is a successful read in the wire decoder. -/
inductive Parsed (b : ByteArray) : Nat → List Nat → Nat → Prop where
  | endAt {o : Nat} (room : o ≤ 8*b.size) : Parsed b o [] o
  | cons {o q e : Nat} {qs : List Nat} (code : Code b o q)
      (read : unary.run ⟨b,o⟩ = some (q,⟨b,o+used q⟩))
      (rest : Parsed b (o+used q) qs e) :
      Parsed b o (q::qs) e

variable {qs : List Nat} {e : Nat}

theorem correct (s : Scan b o n p v qs e) (h : Buffer b o n p v) : Parsed b o qs e := by
  induction s with
  | endAt => exact .endAt (by have := h.read.room; omega)
  | wide _ room _ ih => exact ih (reload room)
  | append need room width _ ih => exact ih (refill h need room width)
  | emit which can _ ih =>
    obtain ⟨code,next⟩ := consume h which can
    exact .cons code (parse code) (ih next)

theorem bytes (s : Parsed b o qs e) :
    e = o+(qs.map used).sum ∧ e ≤ 8*b.size ∧ o+qs.length ≤ e ∧ e ≤ o+8*qs.length := by
  induction s with
  | endAt room => simp [room]
  | @cons o q e qs c _ _ ih =>
    have := c.cap
    simp only [List.map_cons,List.sum_cons,List.length_cons]
    have : 1 ≤ used q ∧ used q ≤ 8 := by unfold used; split <;> omega
    omega

theorem finish (h : p ≤ b.size) (s : Scan b (8*p) 0 p 0 qs e)
    (ok : e%8 = 0 ∨ ((b.data[e/8]?.getD 0).toNat >>> (e%8)) = 0) :
    Parsed b (8*p) qs e ∧
    PackingWire.align.run ⟨b,e⟩ =
      some ((),⟨b,8*(p+((qs.map used).sum+7)/8)⟩) := by
  have a := correct s (init h)
  obtain ⟨eq,room,_⟩ := bytes a
  exact ⟨a,by rw [show p+((qs.map used).sum+7)/8 = (e+7)/8 by omega];exact aligned room ok⟩

end
end RiceWindow
