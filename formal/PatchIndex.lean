import PatchWords

/-! Indexed exceptions list the modified rows in strictly increasing
order. Their high fields are consumed in the same order. -/
namespace PatchIndex
open PackingWire PatchWords BitWindow
section
set_option maxHeartbeats 550000
set_option maxRecDepth 8192

variable {b : ByteArray} {i j k v n p q e o tag w c : Nat} {s t u : Cursor}
  {lows ix high out : Array Nat}


/-- The slice consumed by read_exact, and the checks on each byte. -/
structure Indices (b : ByteArray) (p n : Nat) (ix : Array Nat) : Prop where
  room : p+ix.size ≤ b.size
  raw : ∀ i, i < ix.size → value ix i = (b.data[p+i]?.getD 0).toNat
  inside : ∀ i, i < ix.size → value ix i < n
  next : ∀ i, i+1 < ix.size → value ix i < value ix (i+1)

theorem ordered (h : Indices b p n ix) (lt : i < j) (pos : j < ix.size) :
    value ix i < value ix j := by
  induction j with
  | zero => omega
  | succ j ih =>
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ lt) with a|rfl
    · exact Nat.lt_trans (ih a (by omega)) (h.next _ pos)
    · exact h.next _ pos

theorem read (h : Indices b p n ix) (pos : i < ix.size) :
    (bits 8).run ⟨b,8*(p+i)⟩ = some (value ix i,⟨b,8*(p+(i+1))⟩) := by
  have addr : p+i < b.data.size := by
    change p+i < b.size
    have := h.room
    omega
  rw [h.raw i pos,Array.getElem?_eq_getElem addr,show 8*(p+(i+1)) = 8*(p+i)+8 by omega]
  exact (read_iff (s := ⟨b,8*(p+i)⟩)).mpr (byte (b := b) addr)

structure Prefix (ix : Array Nat) (i : Nat) (xs : Array Nat) : Prop where
  length : xs.size = i
  same : ∀ j, j < i → xs[j]? = ix[j]?

variable {xs : Array Nat}

theorem point (h : Prefix ix i xs) (pos : i < ix.size) :
    Prefix ix (i+1) (xs.push (value ix i)) := by
  refine ⟨by rw [Array.size_push,h.length],?_⟩
  intro j hj
  rw [Array.getElem?_push,h.length]
  rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hj) with lt|rfl
  · rw [ite_eq_right (Nat.ne_of_lt lt)]
    exact h.same j lt
  · simp [value,Array.getElem?_eq_getElem pos]

theorem previous (h : Prefix ix i xs) (pos : i < ix.size)
    (earlier : Indices b p n ix) (last : xs.back? = some v) : v < value ix i := by
  rw [Array.back?_eq_getElem?,h.length] at last
  have live : 0 < i := by
    cases i with
    | zero => rw [Array.getElem?_eq_none (by rw [h.length]; omega)] at last; contradiction
    | succ i => omega
  rw [h.same _ (by omega)] at last
  have eq : value ix (i-1) = v := by simp [value,last]
  rw [← eq]
  exact ordered earlier (by omega) pos

def fetch (_ : Nat) (xs : Array Nat) : Read (ForInStep (Array Nat)) := do
  let j ← bits 8
  if let some prev := xs.back? then guard (prev < j)
  return .yield (xs.push j)

theorem step (h : Prefix ix i xs) (pos : i < ix.size) (r : Indices b p n ix) :
    (fetch i xs).run ⟨b,8*(p+i)⟩ =
      some (.yield (xs.push (value ix i)),⟨b,8*(p+(i+1))⟩) := by
  simp only [fetch,StateT.run_bind,read r pos,Option.bind_eq_bind,Option.bind]
  cases back : xs.back? with
  | none => rfl
  | some v => simp [guard,previous h pos r back]

theorem walk (h : Prefix ix i xs) (r : Indices b p n ix) (len : i+c = ix.size) :
    (forIn (List.range' i c) xs fetch).run ⟨b,8*(p+i)⟩ =
      some (ix,⟨b,8*(p+ix.size)⟩) := by
  induction c generalizing i xs with
  | zero =>
    have eq : xs = ix := by
      refine Array.ext (by have := h.length; omega) fun j a d => ?_
      simpa only [Array.getElem?_eq_getElem a,Array.getElem?_eq_getElem d,
        Option.some.injEq] using h.same j (by omega)
    rw [eq,show i = ix.size by omega,List.range'_zero,List.forIn_nil]
    rfl
  | succ c ih =>
    have pos : i < ix.size := by omega
    rw [List.range'_succ,List.forIn_cons,StateT.run_bind,step h pos r]
    exact ih (point h pos) (by omega)

theorem read_all (r : Indices b p n ix) :
    (forIn [:ix.size] #[] fetch).run ⟨b,8*p⟩ =
      some (ix,⟨b,8*(p+ix.size)⟩) := by
  have a : Prefix ix 0 #[] := ⟨rfl,by omega⟩
  rw [Std.Legacy.Range.forIn_eq_forIn_range']
  simpa only [Std.Legacy.Range.size,Nat.add_sub_cancel,Nat.div_one,Nat.sub_zero,
    Nat.add_zero] using walk a r (Nat.zero_add _)

theorem decode (live : 0 < n ∧ n ≤ 256)
    (mode : (bits 8).run s = some (tag,u)) (tagged : 33 ≤ tag ∧ tag < 65)
    (body : (do
      let count ← bits 8
      let w ← bits 8
      let raw ← fixed n (tag-33) false
      guard (count+2 ≤ (n+7)/8)
      let ix ← forIn [:count] #[] fetch
      guard (0 < ix.size ∧ ix.size < n)
      extend raw ix (tag-33) w 1 : Read (Array Nat)).run u = some (out,t)) :
    (column n).run s = some (out,t) := by
  have good : tag ≤ 128 := by omega
  have small : ¬ tag ≤ 32 := by omega
  have large : tag < 97 := by omega
  simp only [column,guard,live,true_and,ite_true,pure_bind,StateT.run_bind,mode,
    Option.bind_eq_bind,Option.bind,good,small,large,tagged.2,ite_false]
  exact body

theorem accepted {r a : Cursor} (live : 0 < n ∧ n ≤ 256) (width : k ≤ 31)
    (mode : (bits 8).run s = some (33+k,u))
    (count : (bits 8).run u = some (ix.size,r))
    (header : (bits 8).run r = some (w,a))
    (freq : 0 < ix.size ∧ ix.size < n) (budget : ix.size+2 ≤ (n+7)/8)
    (space : k+w ≤ 32) (low : (fixed n k false).run a = some (lows,⟨b,8*p⟩))
    (len : lows.size = n) (small : Bounded lows k) (indices : Indices b p n ix)
    (top : (fixed ix.size w).run ⟨b,8*(p+ix.size)⟩ = some (high,t))
    (size : high.size = ix.size)
    (fits : ∀ i, i < ix.size → (value high i+1) <<< k < 2^32) :
    (column n).run s = some (scatter ix high k 1 ix.size 0 lows,t) ∧
    (scatter ix high k 1 ix.size 0 lows).size = n ∧
    Bounded (scatter ix high k 1 ix.size 0 lows) 32 := by
  have h : Valid ix high k 1 lows.size := by
    refine ⟨size,?_,fun i j a d => Nat.ne_of_lt (ordered indices a d),fits⟩
    rw [len]
    exact indices.inside
  obtain ⟨run,nrows,safe⟩ := pfor space top h small
  refine ⟨decode live mode (by omega) ?_,nrows.trans len,safe⟩
  simp only [Nat.add_sub_cancel_left,StateT.run_bind,count,header,low,
    Option.bind_eq_bind,Option.bind,guard,budget,ite_true,StateT.run_pure,Option.pure_def,
    true_and,freq,read_all indices,run]

end
end PatchIndex
