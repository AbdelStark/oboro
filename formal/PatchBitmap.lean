import PatchIndex

/-! A PFOR bitmap uses one bit per row. At each byte, clearing
the lowest set bit enumerates the corresponding rows in order. -/
namespace PatchBitmap
open PackingWire PatchWords BitWindow
section
set_option maxHeartbeats 550000
set_option maxRecDepth 8192

variable {b : ByteArray} {i j k v n p q e o tag w c : Nat} {s t u : Cursor}
  {lows ix high out : Array Nat}


def selected (b : ByteArray) (o i : Nat) :=
  ((List.range i).filter (fun j => bit b (o+j))).toArray

theorem member (eq : ix = selected b o n) (pos : i < ix.size) :
    value ix i < n ∧ bit b (o+value ix i) = true := by
  subst ix
  unfold selected at *
  rw [value,Array.getElem?_eq_getElem pos]
  rw [List.size_toArray] at pos
  obtain ⟨index,on⟩ := List.mem_filter.mp (List.getElem_mem pos)
  exact ⟨List.mem_range.mp index,on⟩

theorem ordered (eq : ix = selected b o n) (lt : i < j) (pos : j < ix.size) :
    value ix i < value ix j := by
  subst ix
  unfold selected at *
  rw [value,value,Array.getElem?_eq_getElem pos,
    Array.getElem?_eq_getElem (Nat.lt_trans lt pos)]
  rw [List.size_toArray] at pos
  exact List.pairwise_iff_getElem.mp (List.pairwise_lt_range.filter _)
    i j (Nat.lt_trans lt pos) pos lt

theorem next :
    selected b o (i+1) =
      if bit b (o+i) then (selected b o i).push i else selected b o i := by
  apply Array.toList_inj.mp
  cases h : bit b (o+i) <;> simp [selected,List.range_succ,h]

def pick (j : Nat) (a : Array Nat) : Read (ForInStep (Array Nat)) := do
  if (← bits 1) = 1 then return .yield (a.push j)
  else return .yield a

theorem step (room : o+i+1 ≤ 8*b.size) :
    (pick i (selected b o i)).run ⟨b,o+i⟩ =
      some (.yield (selected b o (i+1)),⟨b,o+(i+1)⟩) := by
  have r := RiceWindow.one (o := o+i) room (bit b (o+i)) rfl
  simp only [pick,StateT.run_bind,r,next,Option.bind_eq_bind,Option.bind]
  cases bit b (o+i) <;> rfl

theorem walk (room : o+n ≤ 8*b.size) (len : i+c = n) :
    (forIn (List.range' i c) (selected b o i) pick).run ⟨b,o+i⟩ =
      some (selected b o n,⟨b,o+n⟩) := by
  induction c generalizing i with
  | zero =>
    rw [List.range'_zero,List.forIn_nil,show i=n by omega]
    rfl
  | succ c ih =>
    rw [List.range'_succ,List.forIn_cons,StateT.run_bind,step (by omega)]
    exact ih (by omega)

theorem read_all (room : o+n ≤ 8*b.size) :
    (forIn [:n] #[] pick).run ⟨b,o⟩ =
      some (selected b o n,⟨b,o+n⟩) := by
  rw [Std.Legacy.Range.forIn_eq_forIn_range']
  have zero : selected b o 0 = #[] := rfl
  simpa only [Std.Legacy.Range.size,Nat.add_sub_cancel,Nat.div_one,Nat.sub_zero,
    Nat.add_zero,zero] using walk room (Nat.zero_add _)

theorem decode (live : 0 < n ∧ n ≤ 256)
    (mode : (bits 8).run s = some (tag,u)) (tagged : 65 ≤ tag ∧ tag < 97)
    (body : (do
      let w ← bits 8
      let raw ← fixed n (tag-65) false
      let ix ← forIn [:n] #[] pick
      align
      guard (ix.size+1 ≥ (n+7)/8)
      guard (0 < ix.size ∧ ix.size < n)
      extend raw ix (tag-65) w 1 : Read (Array Nat)).run u = some (out,t)) :
    (column n).run s = some (out,t) := by
  have good : tag ≤ 128 := by omega
  have small : ¬ tag ≤ 32 := by omega
  have large : ¬ tag < 65 := by omega
  simp only [column,guard,live,true_and,ite_true,pure_bind,StateT.run_bind,mode,
    Option.bind_eq_bind,Option.bind,good,small,large,tagged.2,ite_false]
  exact body

theorem accepted {r : Cursor} (live : 0 < n ∧ n ≤ 256) (width : k ≤ 31)
    (mode : (bits 8).run s = some (65+k,u))
    (header : (bits 8).run u = some (w,r))
    (freq : 0 < ix.size ∧ ix.size < n) (budget : ix.size+1 ≥ (n+7)/8)
    (space : k+w ≤ 32) (low : (fixed n k false).run r = some (lows,⟨b,8*p⟩))
    (len : lows.size = n) (small : Bounded lows k)
    (room : p+(n+7)/8 ≤ b.size) (indices : ix = selected b (8*p) n)
    (pad : n%8 = 0 ∨ ((b.data[p+n/8]?.getD 0).toNat >>> (n%8)) = 0)
    (top : (fixed ix.size w).run ⟨b,8*(p+(n+7)/8)⟩ = some (high,t))
    (size : high.size = ix.size)
    (fits : ∀ i, i < ix.size → (value high i+1) <<< k < 2^32) :
    (column n).run s = some (scatter ix high k 1 ix.size 0 lows,t) ∧
    (scatter ix high k 1 ix.size 0 lows).size = n ∧
    Bounded (scatter ix high k 1 ix.size 0 lows) 32 := by
  have h : Valid ix high k 1 lows.size := by
    refine ⟨size,?_,fun i j a d => Nat.ne_of_lt (ordered indices a d),fits⟩
    rw [len]
    exact fun i hi => (member indices hi).1
  obtain ⟨run,nrows,safe⟩ := pfor space top h small
  have enough : 8*p+n ≤ 8*b.size := by omega
  have read := read_all enough
  rw [← indices] at read
  have last := RiceWindow.aligned enough (by
    rw [show (8*p+n)%8=n%8 by omega,show (8*p+n)/8=p+n/8 by omega]
    exact pad)
  rw [show (8*p+n+7)/8=p+(n+7)/8 by omega] at last
  refine ⟨decode live mode (by omega) ?_,nrows.trans len,safe⟩
  simp only [Nat.add_sub_cancel_left,StateT.run_bind,header,low,
    Option.bind_eq_bind,Option.bind,guard,budget,ite_true,StateT.run_pure,Option.pure_def,
    true_and,freq,read,last,run]

end
end PatchBitmap
