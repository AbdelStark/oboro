import PackingWire

/-! Relate the bit cursor to increasing little-endian bit addresses.
Each window can be consumed one byte at a time or in a machine word. -/
namespace BitWindow
open PackingWire
section
set_option maxHeartbeats 420000
set_option maxRecDepth 8192

def bit (b : ByteArray) (i : Nat) : Bool :=
  ((b.data[i/8]?.getD 0).toNat).testBit (i%8)

structure Reads (b : ByteArray) (o n v : Nat) : Prop where
  room : o + n ≤ 8*b.size
  fits : v < 2^n
  atBit : ∀ i, i < n → v.testBit i = bit b (o+i)

variable {b : ByteArray} {o n v k a m w : Nat}

theorem unique (hx : Reads b o n v) (hy : Reads b o n w) : v = w := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  by_cases small : i < n
  · rw [hx.atBit i small,hy.atBit i small]
  have h : 2^n ≤ 2^i := Nat.pow_le_pow_right (by decide) (by omega)
  rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hx.fits h),
    Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hy.fits h)]

theorem empty (ok : o ≤ 8*b.size) : Reads b o 0 0 :=
  ⟨ok,by decide,by omega⟩

theorem byte (h : k < b.size) : Reads b (8*k) 8 b[k].toNat := by
  refine ⟨by omega,UInt8.toNat_lt _,?_⟩
  intro i hi
  have inside : k < b.data.size := h
  rw [bit,show (8*k+i)/8 = k by omega,show (8*k+i)%8 = i by omega,
    Array.getElem?_eq_getElem inside]
  rfl

theorem join (lo : Reads b o n v) (hi : Reads b (o+n) m w) :
    Reads b o (n+m) (v + (w <<< n)) := by
  rw [Nat.shiftLeft_eq,Nat.mul_comm w,Nat.add_comm v]
  refine ⟨by have := hi.room; omega,?_,?_⟩
  · rw [Nat.pow_add]
    have h := Nat.mul_le_mul_left (2^n) hi.fits
    rw [Nat.mul_succ] at h
    have := lo.fits
    omega
  · intro j hj
    rw [Nat.testBit_two_pow_mul_add _ lo.fits]
    split
    · exact lo.atBit _ (by assumption)
    · rw [hi.atBit (j-n) (by omega),show o+n+(j-n) = o+j by omega]

theorem merge (lo : Reads b o n v) (hi : Reads b (o+n) m w) :
    Reads b o (n+m) (v ||| (w <<< n)) := by
  rw [Nat.or_comm,← Nat.shiftLeft_add_eq_or_of_lt lo.fits,Nat.add_comm _ v]
  exact join lo hi

theorem slice (word : Reads b o n v) (room : k+m ≤ n) :
    Reads b (o+k) m ((v >>> k) % 2^m) := by
  refine ⟨by have := word.room; omega,Nat.mod_lt _ (Nat.two_pow_pos _),?_⟩
  intro i hi
  rw [Nat.testBit_mod_two_pow,Nat.testBit_shiftRight,word.atBit (k+i) (by omega),
    Nat.add_assoc o k i]
  simp [hi]

theorem extract (word : Reads b o n v) (room : k+m ≤ n) :
    Reads b (o+k) m ((v >>> k) &&& (2^m-1)) := by
  rw [Nat.and_two_pow_sub_one_eq_mod]
  exact slice word room

def load (b : ByteArray) (base i v : Nat) : Read (ForInStep Nat) := do
  if h : base+i < b.size then
    return .yield (v + (b[base+i].toNat <<< (8*i)))
  else failure

theorem scan (base i count : Nat) (init : Reads b (8*base) (8*i) v)
    {s t : Cursor} (ok : (forIn (List.range' i count) v (load b base)).run s = some (w,t)) :
    Reads b (8*base) (8*(i+count)) w ∧ s = t := by
  induction count generalizing i v with
  | zero =>
    rw [List.range'_zero,List.forIn_nil] at ok
    change some (v,s) = some (w,t) at ok
    cases ok
    exact ⟨init,rfl⟩
  | succ count ih =>
    rw [List.range'_succ,List.forIn_cons] at ok
    by_cases h : base+i < b.size
    · have value : load b base i v = pure (.yield (v + (b[base+i].toNat <<< (8*i)))) := by
        simp [load,h]
      rw [value,pure_bind] at ok
      have more := byte h
      rw [Nat.left_distrib] at more
      have next := join init more
      rw [← Nat.mul_succ] at next
      rw [show i+count.succ=i.succ+count by omega]
      exact ih _ next ok
    · have bad : load b base i v = failure := by simp [load,h]
      rw [bad,StateT.run_bind] at ok
      change none = some (w,t) at ok
      cases ok

theorem bits_read {s t : Cursor} (ok : (bits n).run s = some (v,t)) :
    Reads s.bytes s.offset n v ∧ t = {s with offset := s.offset+n} := by
  simp only [bits,StateT.run_bind,StateT.run_get,pure_bind] at ok
  obtain ⟨⟨_,u⟩,g,ok⟩ := Option.bind_eq_some_iff.mp ok
  by_cases room : s.offset + n ≤ 8*s.bytes.size
  · obtain ⟨⟨w,z⟩,run,last⟩ := Option.bind_eq_some_iff.mp ok
    let base := s.offset / 8
    let count := (n + s.offset%8 + 7)/8
    change (forIn [:count] 0 (load s.bytes base)).run u = some (w,z) at run
    rw [Std.Legacy.Range.forIn_eq_forIn_range'] at run
    simp only [Std.Legacy.Range.size,Nat.add_sub_cancel,Nat.div_one,Nat.sub_zero] at run
    have read := (scan base 0 count (empty (b := s.bytes) (by unfold base; omega)) run).1
    change some ((w >>> (s.offset%8)) % (1 <<< n),{s with offset := s.offset+n}) =
      some (v,t) at last
    cases last
    rw [Nat.shiftLeft_eq,Nat.one_mul]
    have word := slice read (k := s.offset%8) (m := n) (by unfold count; omega)
    rw [show 8*base+s.offset%8 = s.offset by unfold base; omega] at word
    exact ⟨word,rfl⟩
  · simp [guard,room] at g
    cases g

theorem rest (h : Reads b o n v) (off : k ≤ n) :
    Reads b (o+k) (n-k) (v >>> k) := by
  have x := slice h (m := n-k) (k := k) (by omega)
  have small : v >>> k < 2^(n-k) := by
    rw [Nat.shiftRight_eq_div_pow,Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _),
      ← Nat.pow_add,Nat.sub_add_cancel off]
    exact h.fits
  rw [Nat.mod_eq_of_lt small] at x
  exact x

def little (b : ByteArray) (base : Nat) : Nat → Nat
  | 0 => 0
  | i+1 => little b base i ||| ((b.data[base+i]?.getD 0).toNat <<< (8*i))

theorem little_reads (base : Nat) (room : base+n ≤ b.size) :
    Reads b (8*base) (8*n) (little b base n) := by
  induction n with
  | zero => exact empty (by omega)
  | succ n ih =>
    have inside : base+n < b.data.size := by change base+n < b.size; omega
    rw [little,Array.getElem?_eq_getElem inside,Nat.mul_succ]
    have x := byte (b := b) inside
    rw [Nat.left_distrib] at x
    exact merge (ih (by omega)) x

theorem on_wire {s t : Cursor} (ok : (bits n).run s = some (v,t))
    (window : Reads s.bytes s.offset n w) : v = w := unique (bits_read ok).1 window

theorem aligned {s t : Cursor} (ok : align.run s = some ((),t)) :
    let k := (8-s.offset%8)%8
    Reads s.bytes s.offset k 0 ∧ t = {s with offset := s.offset+k} ∧ t.offset%8 = 0 := by
  simp only [align,StateT.run_bind,StateT.run_get,pure_bind] at ok
  obtain ⟨⟨x,u⟩,bits_ok,gate⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨read,rfl⟩ := bits_read bits_ok
  by_cases zero : x = 0
  · subst x
    simp [guard] at gate
    subst t
    exact ⟨read,rfl,by dsimp; omega⟩
  · simp [guard,zero] at gate
    cases gate

theorem walk (base i count : Nat) (room : base+(i+count) ≤ b.size) (s : Cursor) :
    ∃ w, (forIn (List.range' i count) v (load b base)).run s = some (w,s) := by
  induction count generalizing v i with
  | zero =>
    rw [List.range'_zero,List.forIn_nil]
    exact ⟨v,rfl⟩
  | succ count ih =>
    rw [List.range'_succ,List.forIn_cons]
    have h : base+i < b.size := by omega
    have value : load b base i v = pure (.yield (v + (b[base+i].toNat <<< (8*i)))) := by
      simp [load,h]
    rw [value,pure_bind]
    exact ih _ (by omega)

theorem available (s : Cursor) (room : s.offset+n ≤ 8*s.bytes.size) :
    ∃ v, (bits n).run s = some (v,{s with offset := s.offset+n}) := by
  let base := s.offset/8
  let count := (n + s.offset%8 + 7)/8
  obtain ⟨w,ok⟩ := walk (b := s.bytes) (v := 0) base 0 count
    (by unfold base count; omega) s
  have access : (forIn [:count] 0 (load s.bytes base)).run s = some (w,s) := by
    rw [Std.Legacy.Range.forIn_eq_forIn_range']
    simpa only [Std.Legacy.Range.size,Nat.add_sub_cancel,Nat.div_one,Nat.sub_zero] using ok
  simp only [bits,StateT.run_bind,StateT.run_get,pure_bind,guard,room,ite_true,
    StateT.run_pure]
  refine ⟨(w >>> (s.offset%8)) % (1 <<< n),?_⟩
  change ((forIn [:count] 0 (load s.bytes base)).run s >>= fun p =>
    some ((p.1 >>> (s.offset%8)) % (1 <<< n),{s with offset := s.offset+n})) = _
  rw [access]
  rfl

theorem read_iff {s : Cursor} : (bits n).run s = some (v,{s with offset := s.offset+n}) ↔
    Reads s.bytes s.offset n v := by
  refine ⟨fun h => (bits_read h).1,fun h => ?_⟩
  obtain ⟨w,ok⟩ := available s h.room
  rw [on_wire ok h] at ok
  exact ok

end
end BitWindow
