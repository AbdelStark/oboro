import BitWindow

/-! A sequence of little-endian fields determines the same decoded
array whether the receiver groups them into 64-bit loads or refills
an accumulator. -/
namespace FixedPacking
open PackingWire BitWindow
section
set_option maxHeartbeats 480000
set_option maxRecDepth 8192

variable {b : ByteArray} {o n d i u a x k j w v : Nat} {xs : Array Nat}

def atRow (o d i : Nat) := o+i*d

theorem next : atRow o d (i+1) = atRow o d i+d := by
  rw [atRow,atRow,Nat.succ_mul,Nat.add_assoc]

structure Fields (b : ByteArray) (o n d : Nat) (xs : Array Nat) : Prop where
  size : xs.size = n
  get : ∀ i (h : i < n), Reads b (atRow o d i) d (xs[i]'(by rw [size]; exact h))

def Peak (xs : Array Nat) (p : Nat) :=
  ∀ i (h : i < xs.size), xs[i] ≤ p

structure Prefix (xs : Array Nat) (i : Nat) (ys : Array Nat) (p : Nat) : Prop where
  size : ys.size = i
  eq : ∀ j, j < i → ys[j]? = xs[j]?
  peak : Peak ys p

variable {ys : Array Nat}

theorem extend (a : Prefix xs i ys u) (h : i < xs.size) :
    Prefix xs (i+1) (ys.push xs[i]) (max u xs[i]) := by
  refine ⟨by rw [Array.size_push,a.size],?_,?_⟩
  · intro j hj
    rw [Array.getElem?_push,a.size]
    split
    · subst j
      exact (Array.getElem?_eq_getElem h).symm
    · exact a.eq j (by omega)
  · intro j hj
    rw [Array.getElem_push]
    split
    · exact Nat.le_trans (a.peak _ (by assumption)) (Nat.le_max_left _ _)
    · exact Nat.le_max_right _ _

def put (d : Nat) (_ : Nat) (state : Array Nat × Nat) :
    Read (ForInStep (Array Nat × Nat)) := do
  let v ← bits d
  return .yield (state.1.push v, max state.2 v)

theorem walk (c : Fields b o n d xs) (a : Prefix xs i ys u)
    (endAt : i+k = n) :
    ∃ p, Peak xs p ∧ (forIn (List.range' i k) (ys,u) (put d)).run
      ⟨b,atRow o d i⟩ = some ((xs,p),⟨b,atRow o d n⟩) := by
  induction k generalizing i ys u with
  | zero =>
    have eq : ys = xs := by
      apply Array.ext (by rw [a.size,c.size]; omega)
      intro j h h'
      have e := a.eq j (by rw [← a.size]; exact h)
      simpa only [Array.getElem?_eq_getElem h,Array.getElem?_eq_getElem h',
        Option.some.injEq] using e
    subst ys
    refine ⟨u,a.peak,?_⟩
    rw [List.range'_zero,List.forIn_nil,show i=n by omega]
    rfl
  | succ k ih =>
    have idx : i < xs.size := by rw [c.size]; omega
    obtain ⟨p,hp,run⟩ := ih (extend a idx) (by omega)
    refine ⟨p,hp,?_⟩
    have read := (read_iff (s := ⟨b,atRow o d i⟩)).mpr (c.get i (by omega))
    rw [List.range'_succ,List.forIn_cons,StateT.run_bind]
    simp only [put,StateT.run_bind,read,StateT.run_pure]
    rw [next] at run
    exact run

def pad (p : Nat) := (8-p%8)%8

theorem align_run (h : Reads b o (pad o) 0) :
    align.run ⟨b,o⟩ = some ((),⟨b,o+pad o⟩) := by
  have eq := (read_iff (s := ⟨b,o⟩)).mpr h
  simp only [align,StateT.run_bind,StateT.run_get,pure_bind]
  unfold pad at eq
  rw [eq]
  rfl

def Joined (xs : Array Nat) (u : Nat) :=
  ∀ j, u.testBit j = true ↔ ∃ i, ∃ hi : i < xs.size, xs[i].testBit j = true

theorem initial : Joined #[] 0 := by
  intro j
  simp

theorem push (h : Joined xs u) : Joined (xs.push v) (u ||| v) := by
  intro j
  rw [Nat.testBit_or,Bool.or_eq_true,h j]
  constructor
  · rintro (⟨i,hi,yes⟩ | last)
    · refine ⟨i,by rw [Array.size_push];omega,?_⟩
      simp only [Array.getElem_push,hi,yes,↓reduceDIte]
    · exact ⟨xs.size,by simp,by simp [last]⟩
  · rintro ⟨i,h,yes⟩
    rw [Array.getElem_push] at yes
    split at yes
    · exact .inl ⟨i,by assumption,yes⟩
    · exact .inr yes

theorem sufficient (h : Joined xs u) (yes : u.testBit (d-1) = true) (peak : Peak xs a) :
    a ≥ 1 <<< (d-1) := by
  obtain ⟨i,hi,bit⟩ := (h _).mp yes
  rw [Nat.shiftLeft_eq,Nat.one_mul]
  have upper := peak i hi
  by_cases lt : xs[i] < 2^(d-1)
  · rw [Nat.testBit_lt_two_pow lt] at bit
    cases bit
  omega

variable {minimal : Bool}

theorem block (c : Fields b o n d xs) (pos : 0 < d) (width : d ≤ 32)
    (tail : Reads b (atRow o d n) (pad (atRow o d n)) 0)
    (union : Joined xs u) (check : minimal = true → u.testBit (d-1) = true) :
    (fixed n d minimal).run ⟨b,o⟩ =
      some (xs,⟨b,atRow o d n + pad (atRow o d n)⟩) := by
  have init : Prefix xs 0 (Array.emptyWithCapacity n) 0 :=
    ⟨rfl,by omega,by intro i h; exact False.elim (Nat.not_lt_zero i h)⟩
  obtain ⟨p,hp,run⟩ := walk c init (k := n) (Nat.zero_add _)
  have loop : (forIn [:n] (Array.emptyWithCapacity n,0) (put d)).run ⟨b,o⟩ =
      some ((xs,p),⟨b,atRow o d n⟩) := by
    rw [Std.Legacy.Range.forIn_eq_forIn_range']
    have start : atRow o d 0 = o := by simp [atRow]
    rw [start] at run
    simpa only [Std.Legacy.Range.size,Nat.add_sub_cancel,Nat.div_one,Nat.sub_zero] using run
  have ne : d ≠ 0 := Nat.ne_of_gt pos
  simp only [fixed,guard,width,ite_true,pure_bind,ne,ite_false,StateT.run_bind]
  unfold put at loop
  rw [loop]
  simp only [Option.bind_eq_bind,Option.bind,align_run tail]
  cases minimal
  · rfl
  · have key := sufficient union (check rfl) hp
    simp [key]

theorem zero : (fixed n 0 minimal).run ⟨b,o⟩ =
    some (Array.replicate n 0,⟨b,o⟩) := by rfl

theorem minimal_iff (c : Fields b o n d xs) (pos : 0 < d) (union : Joined xs u) :
    u.testBit (d-1) = true ↔ ∃ i, ∃ hi : i < xs.size, 2^(d-1) ≤ xs[i] := by
  rw [union]
  constructor
  · rintro ⟨i,hi,yes⟩
    refine ⟨i,hi,Nat.le_of_not_gt fun h => ?_⟩
    rw [Nat.testBit_lt_two_pow h] at yes
    cases yes
  · rintro ⟨i,hi,ge⟩
    refine ⟨i,hi,Nat.testBit_of_two_pow_le_and_two_pow_add_one_gt ge ?_⟩
    rw [Nat.sub_add_cancel pos]
    exact (c.get i (by rw [← c.size];exact hi)).fits

/-- The mask and preceding shifts in unpack_fixed, with the payload
starting at byte o. -/
def lane (b : ByteArray) (o i d j : Nat) :=
  (((little b (o+i*d/8) 8 >>> (i*d%8)) >>> (j*d)) &&& (2^d-1))

theorem grouped (room : o+i*d/8+8 ≤ b.size) (limit : (j+1)*d ≤ 56) :
    Reads b (atRow (8*o) d (i+j)) d (lane b o i d j) := by
  have word := little_reads (n := 8) (o+i*d/8) room
  have ok : i*d%8+j*d+d ≤ 8*8 := by rw [Nat.succ_mul] at limit; omega
  have key := extract word (k := i*d%8+j*d) (m := d) ok
  rw [Nat.shiftRight_add] at key
  rw [show atRow (8*o) d (i+j) = 8*(o+i*d/8)+(i*d%8+j*d) by
    rw [atRow,Nat.add_mul]; omega]
  exact key

theorem lanes (room : o+i*d/8+8 ≤ b.size)
    (mode : (d ≤ 14 ∧ j < 4) ∨ (d ≤ 28 ∧ j < 2)) :
    Reads b (atRow (8*o) d (i+j)) d (lane b o i d j) ∧ lane b o i d j < 2^32 := by
  have lim : (j+1)*d ≤ 56 := by
    rcases mode with ⟨small,lo⟩ | ⟨small,lo⟩
    · exact Nat.mul_le_mul (show j+1 ≤ 4 from lo) small
    · exact Nat.mul_le_mul (show j+1 ≤ 2 from lo) small
  have r := grouped room lim
  exact ⟨r,Nat.lt_of_lt_of_le r.fits (Nat.pow_le_pow_right (by decide) (by omega))⟩

structure Buffer (b : ByteArray) (endByte addr used nextByte word : Nat) : Prop where
  stop : endByte ≤ b.size
  past : nextByte ≤ endByte
  boundary : addr+used = 8*nextByte
  space : used ≤ 39
  read : Reads b addr used word

variable {e : Nat}

theorem init (limit : e ≤ b.size) (before : o/8 < e) :
    Buffer b e o (8-o%8) (o/8+1)
      ((b[o/8]'(Nat.lt_of_lt_of_le before limit)).toNat >>> (o%8)) := by
  have x := rest (byte (b := b) (Nat.lt_of_lt_of_le before limit)) (k := o%8) (by omega)
  rw [show 8*(o/8)+o%8 = o by omega] at x
  exact ⟨limit,before,by omega,by omega,x⟩

theorem exhausted (limit : e ≤ b.size) (endAt : o ≤ 8*e) (past : e ≤ o/8) :
    Buffer b e o 0 (o/8) 0 :=
  ⟨limit,by omega,by omega,by decide,BitWindow.empty (by omega)⟩

theorem refill (s : Buffer b e o u i v) (need : u < d) (width : d ≤ 32)
    (room : o+d ≤ 8*e) :
    i < e ∧ Buffer b e o (u+8) (i+1) (v ||| ((b.data[i]?.getD 0).toNat <<< u)) := by
  have eq := s.boundary
  have lo : i < e := by omega
  have avail := Nat.lt_of_lt_of_le lo s.stop
  have hi := byte (b := b) avail
  rw [← eq] at hi
  rw [Array.getElem?_eq_getElem (show i < b.data.size from avail)]
  exact ⟨lo,s.stop,lo,by omega,by omega,merge s.read hi⟩

theorem pop (s : Buffer b e o u i v) (ready : d ≤ u) :
    Reads b o d (v &&& (2^d-1)) ∧ Buffer b e (o+d) (u-d) i (v >>> d) := by
  have r := extract s.read (k := 0) (m := d) (by omega)
  rw [Nat.add_zero,Nat.shiftRight_zero] at r
  exact ⟨r,s.stop,s.past,by have := s.boundary;omega,
    by have := s.space;omega,rest s.read ready⟩

theorem fits (s : Buffer b e o u i v) : v < 2^64 :=
  Nat.lt_of_lt_of_le s.read.fits (Nat.pow_le_pow_right (by decide)
    (Nat.le_trans s.space (by decide)))

theorem done (s : Buffer b e o u i v) (bytes : e = (o+7)/8) :
    i = e ∧ u = pad o ∧ (v = 0 ↔ Reads b o (pad o) 0) := by
  have := s.boundary
  have := s.past
  have rest : u = pad o := by unfold pad; omega
  refine ⟨by omega,rest,?_⟩
  rw [← rest]
  exact ⟨fun h => h ▸ s.read,fun h => BitWindow.unique s.read h⟩

end
end FixedPacking
