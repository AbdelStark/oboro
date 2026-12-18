import FixedPacking

/-! All accepted fixed-width reads use the same positions, including
the switch from grouped loads to a scalar tail. -/
namespace UnpackTrace
open PackingWire BitWindow FixedPacking
section
set_option maxHeartbeats 550000
set_option maxRecDepth 8192

variable {b : ByteArray} {o e n d i u a x k j w v p count : Nat} {xs : Array Nat}

structure Values (b : ByteArray) (o d i : Nat) (xs : Array Nat) (u : Nat) : Prop where
  rows : Fields b (8*o) i d xs
  union : Joined xs u

theorem emit (h : Values b o d i xs u) (read : Reads b (atRow (8*o) d i) d v) :
    Values b o d (i+1) (xs.push v) (u ||| v) := by
  refine ⟨⟨by rw [Array.size_push,h.rows.size],?_⟩,push h.union⟩
  intro j hj
  rw [Array.getElem_push]
  split
  · exact h.rows.get j (by rw [← h.rows.size];assumption)
  · have eq : j = i := by have := h.rows.size;omega
    subst j
    exact read

/-- Each row in a full word has its own output index. -/
inductive Grouped (b : ByteArray) (o e d : Nat) : Nat → Array Nat → Nat → Prop
  | start : Grouped b o e d 0 #[] 0
  | store {i j u : Nat} {xs : Array Nat}
      (prior : Grouped b o e d (i+j) xs u)
      (room : o+i*d/8+8 ≤ e)
      (mode : (d ≤ 14 ∧ j < 4) ∨ (d ≤ 28 ∧ j < 2)) :
      Grouped b o e d (i+j+1) (xs.push (lane b o i d j)) (u ||| lane b o i d j)

theorem first (h : Grouped b o e d i xs u) (limit : e ≤ b.size) :
    Values b o d i xs u := by
  induction h with
  | start => exact ⟨⟨rfl,by omega⟩,initial⟩
  | store _ room mode ih =>
    exact emit ih (lanes (Nat.le_trans room limit) mode).1

def address (o d i : Nat) := (atRow (8*o) d i)/8
def off (o d i : Nat) := (atRow (8*o) d i)%8

theorem split_at : address o d i = o+i*d/8 ∧ off o d i = i*d%8 := by
  unfold address off atRow
  omega

abbrev nextByte (b : ByteArray) (p : Nat) := (b.data[p]?.getD 0).toNat

/-- State at scalar loop boundaries. The indices are the row count,
the emitted words, their union, the number of buffered bits, the
index of the next byte and the value in the shift register. -/
inductive Tail (b : ByteArray) (o e d n : Nat) :
    Nat → Array Nat → Nat → Nat → Nat → Nat → Prop
  | start {i u : Nat} {xs : Array Nat}
      (h : Grouped b o e d i xs u) (rows : i ≤ n) (left : address o d i < e) :
      Tail b o e d n i xs u (8-off o d i) (address o d i+1)
        (nextByte b (address o d i) >>> off o d i)
  | empty {i u : Nat} {xs : Array Nat}
      (h : Grouped b o e d i xs u) (rows : i ≤ n) (endAt : e ≤ address o d i) :
      Tail b o e d n i xs u 0 (address o d i) 0
  | append {i u k p v : Nat} {xs : Array Nat}
      (h : Tail b o e d n i xs u k p v) (more : i < n) (need : k < d) :
      Tail b o e d n i xs u (k+8) (p+1) (v ||| (nextByte b p <<< k))
  | low {i u k p v : Nat} {xs : Array Nat}
      (h : Tail b o e d n i xs u k p v) (more : i < n) (ready : d ≤ k) :
      Tail b o e d n (i+1) (xs.push (v &&& (2^d-1))) (u ||| (v &&& (2^d-1)))
        (k-d) p (v >>> d)

theorem covered (bytes : e = (atRow (8*o) d n+7)/8) (rows : i ≤ n) :
    atRow (8*o) d i ≤ 8*e := by
  have := Nat.mul_le_mul_right d rows
  unfold atRow at *
  omega

theorem state (h : Tail b o e d n i xs u k p v) (limit : e ≤ b.size)
    (bytes : e = (atRow (8*o) d n+7)/8) (width : d ≤ 32) :
    Values b o d i xs u ∧ Buffer b e (atRow (8*o) d i) k p v := by
  induction h with
  | @start i u xs h rows left =>
    have inside : address o d i < b.data.size := Nat.lt_of_lt_of_le left limit
    unfold nextByte
    rw [Array.getElem?_eq_getElem inside]
    exact ⟨first h limit,init limit left⟩
  | empty h rows endAt =>
    exact ⟨first h limit,exhausted limit (covered bytes rows) endAt⟩
  | append _ more need ih =>
    have room := covered bytes more
    rw [next] at room
    exact ⟨ih.1,(refill ih.2 need width room).2⟩
  | low _ _ ready ih =>
    obtain ⟨r,new⟩ := pop ih.2 ready
    rw [← next] at new
    exact ⟨emit ih.1 r,new⟩

theorem can_fetch (h : Tail b o e d n i xs u k p v) (limit : e ≤ b.size)
    (bytes : e = (atRow (8*o) d n+7)/8) (width : d ≤ 32)
    (more : i < n) (need : k < d) :
    p < e ∧ k < 32 ∧ v ||| (nextByte b p <<< k) < 2^64 := by
  have room := covered bytes more
  rw [next] at room
  have r := refill (state h limit bytes width).2 need width room
  exact ⟨r.1,by omega,fits r.2⟩

theorem endByte (h : Tail b o e d n n xs u k p v) (limit : e ≤ b.size)
    (bytes : e = (atRow (8*o) d n+7)/8) (width : d ≤ 32) :
    p = e ∧ k = pad (atRow (8*o) d n) ∧
    (v = 0 ↔ Reads b (atRow (8*o) d n) (pad (atRow (8*o) d n)) 0) :=
  done (state h limit bytes width).2 bytes

/-- An accepted physical read implies success of the frame model
from the same byte address. No per-field agreement hypothesis. -/
theorem accepted {minimal : Bool} (h : Tail b o e d n n xs u k p 0) (limit : e ≤ b.size)
    (bytes : e = (atRow (8*o) d n+7)/8) (pos : 0 < d) (width : d ≤ 32)
    (check : minimal = true → u.testBit (d-1) = true) :
    (fixed n d minimal).run ⟨b,8*o⟩ = some (xs,⟨b,8*e⟩) := by
  obtain ⟨res,s⟩ := state h limit bytes width
  have finish := done s bytes
  have close : atRow (8*o) d n + pad (atRow (8*o) d n) = 8*e := by
    rw [← finish.2.1,s.boundary,finish.1]
  rw [← close]
  exact block res.rows pos width (finish.2.2.mp rfl) res.union check

end
end UnpackTrace
