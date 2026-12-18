import PatchWords

/-! Restore the words from a sequence of quotients and the
optional array of Rice escapes. -/
namespace RiceColumn
open PackingWire PatchWords
section
set_option maxHeartbeats 600000
set_option maxRecDepth 8192

abbrev State := Array Nat × Array Nat

variable {b : ByteArray} {i j k v n p q e o tag : Nat} {xs : State}
  {lows ix high out : Array Nat} {qs : List Nat} {s t : Cursor}


/-- The state stores the escape positions followed by the word array.
Escaped and unread rows still hold only their low bits. -/
structure Ready (k n i : Nat) (xs : State) : Prop where
  len : xs.2.size = n
  words : Bounded xs.2 32
  next : ∀ j, i ≤ j → j < n → value xs.2 j < 2^k
  past : ∀ r, r < xs.1.size → value xs.1 r < i
  bare : ∀ r, r < xs.1.size → value xs.2 (value xs.1 r) < 2^k
  ordered : ∀ a d, a < d → d < xs.1.size → value xs.1 a < value xs.1 d

theorem init (width : k ≤ 31) (len : lows.size = n) (low : Bounded lows k) :
    Ready k n 0 (#[],lows) :=
  ⟨len,widen low (by omega),fun j _ h => low j (by omega),by simp,by simp,by simp⟩

def step (k i q : Nat) (xs : State) : State :=
  if q = 8 then (xs.1.push i,xs.2)
  else (xs.1,xs.2.modify i (· ||| (q <<< k)))

theorem left (r : Nat) (lt : r < ix.size) (i : Nat) : value (ix.push i) r = value ix r := by
  rw [value,Array.getElem?_push,ite_eq_right (Nat.ne_of_lt lt)]
  rfl

theorem last (i : Nat) : value (ix.push i) ix.size = i := by
  simp [value]

theorem escape (h : Ready k n i xs) (pos : i < n) :
    Ready k n (i+1) (step k i 8 xs) := by
  simp only [step,ite_true]
  refine ⟨h.len,h.words,fun j lo => h.next j (by omega),?_,?_,?_⟩
  · intro r hr
    simp only [Array.size_push] at hr
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hr) with lt|eq
    · rw [left r lt]
      exact Nat.lt_succ_of_lt (h.past _ lt)
    · rw [eq,last]
      omega
  · intro r hr
    simp only [Array.size_push] at hr
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hr) with lt|eq
    · rw [left r lt]
      exact h.bare _ lt
    · rw [eq,last]
      exact h.next i (by omega) pos
  · intro a d ha hd
    simp only [Array.size_push] at hd
    have lt : a < xs.1.size := by omega
    rw [left a lt]
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hd) with u|eq
    · rw [left d u]
      exact h.ordered _ _ ha u
    · rw [eq,last]
      exact h.past _ lt

theorem normal (h : Ready k n i xs) (ord : q ≠ 8) (small : q <<< k < 2^32) :
    Ready k n (i+1) (step k i q xs) := by
  simp only [step,ord,ite_false]
  refine ⟨by rw [Array.size_modify,h.len],bounded_or h.words small _,?_,
    fun r hr => Nat.lt_succ_of_lt (h.past _ hr),?_,h.ordered⟩
  · intro j lt hi
    rw [value,Array.getElem?_modify,ite_eq_right (show i ≠ j by omega)]
    exact h.next j (by omega) hi
  · intro r hr
    rw [value,Array.getElem?_modify,ite_eq_right (Nat.ne_of_gt (h.past _ hr))]
    exact h.bare _ hr

def assemble (k : Nat) : Nat → List Nat → State → State
  | _,[],a => a
  | i,q::rest,a => assemble k (i+1) rest (step k i q a)

def one (k i : Nat) (xs : State) : Read (ForInStep State) := do
  let q ← unary
  if q = 8 then return .yield (xs.1.push i,xs.2)
  else
    guard (q <<< k < 2^32)
    return .yield (xs.1,xs.2.modify i (· + (q <<< k)))

def Ok (k q : Nat) := q ≠ 8 → q <<< k < 2^32

theorem emit (h : Ready k n i xs) (pos : i < n) (ok : Ok k q)
    (read : unary.run ⟨b,o⟩ = some (q,⟨b,o+RiceWindow.used q⟩)) :
    (one k i xs).run ⟨b,o⟩ =
      some (.yield (step k i q xs),⟨b,o+RiceWindow.used q⟩) ∧
    Ready k n (i+1) (step k i q xs) := by
  simp only [one,StateT.run_bind,read,Option.bind_eq_bind,Option.bind]
  by_cases esc : q = 8
  · subst q
    exact ⟨rfl,escape h pos⟩
  · refine ⟨?_,normal h esc (ok esc)⟩
    simp [step,esc,guard,ok esc,PatchWords.join (h.next _ (Nat.le_refl _) pos)]

theorem loop (stream : RiceWindow.Parsed b o qs e) (h : Ready k n i xs)
    (pos : i+qs.length = n) (safe : ∀ q ∈ qs, Ok k q) :
    (forIn (List.range' i qs.length) xs (one k)).run ⟨b,o⟩ =
      some (assemble k i qs xs,⟨b,e⟩) ∧
    Ready k n n (assemble k i qs xs) := by
  induction stream generalizing i xs with
  | endAt =>
    simp only [List.length_nil,Nat.add_zero] at pos
    subst i
    rw [List.length_nil,List.range'_zero,List.forIn_nil]
    exact ⟨rfl,h⟩
  | @cons o q e qs _ read _ ih =>
    rw [List.length_cons] at pos
    obtain ⟨store,next⟩ := emit h (by omega) (safe q (by simp)) read
    obtain ⟨tail,lastOk⟩ := ih next (by omega) fun z hz => safe z (by simp [hz])
    rw [List.length_cons,List.range'_succ,List.forIn_cons,StateT.run_bind,store]
    exact ⟨tail,lastOk⟩

def finish (k : Nat) (xs : State) : Read (Array Nat) := do
  if xs.1.isEmpty then return xs.2
  extend xs.2 xs.1 k (← bits 8) 8

inductive Tail (k : Nat) (xs : State) : Cursor → Array Nat → Cursor → Prop where
  | none {s : Cursor} (empty : xs.1.isEmpty = true) : Tail k xs s xs.2 s
  | some {s u t : Cursor} {w : Nat} {hi : Array Nat}
      (present : xs.1.isEmpty = false)
      (width : (bits 8).run s = some (w,u)) (space : k+w ≤ 32)
      (top : (fixed xs.1.size w).run u = some (hi,t)) (size : hi.size = xs.1.size)
      (fits : ∀ i, i < xs.1.size → (value hi i+8) <<< k < 2^32) :
      Tail k xs s (scatter xs.1 hi k 8 xs.1.size 0 xs.2) t

theorem restore (h : Ready k n n xs) (endAt : Tail k xs s out t) :
    (finish k xs).run s = some (out,t) ∧ out.size = n ∧ Bounded out 32 := by
  cases endAt with
  | none empty =>
    simp [finish,empty,h.len,h.words]
  | @some _ _ w hi present width space top size fits =>
    have valid : Valid xs.1 hi k 8 xs.2.size := by
      refine ⟨size,?_,fun a d ha hd => Nat.ne_of_lt (h.ordered a d ha hd),fits⟩
      rw [h.len]
      exact h.past
    obtain ⟨run,len,safe⟩ := correct space top valid h.words h.bare
    refine ⟨?_,len.trans h.len,safe⟩
    simp [finish,present,StateT.run_bind,width,run]

def rice (n k : Nat) : Read (Array Nat) := do
  let data ← fixed n k false
  let xs ← forIn [:n] (#[],data) (one k)
  align
  finish k xs

theorem body (width : k ≤ 31)
    (low : (fixed n k false).run s = some (lows,⟨b,o⟩))
    (size : lows.size = n) (small : Bounded lows k)
    (stream : RiceWindow.Parsed b o qs e) (count : qs.length = n)
    (safe : ∀ q ∈ qs, Ok k q)
    (pad : PackingWire.align.run ⟨b,e⟩ = some ((),u))
    (tail : Tail k (assemble k 0 qs (#[],lows)) u out t) :
    (rice n k).run s = some (out,t) ∧ out.size = n ∧ Bounded out 32 := by
  obtain ⟨parse,h⟩ := loop stream (init width size small) (by omega) safe
  obtain ⟨endAt,len,bounded⟩ := restore h tail
  refine ⟨?_,len,bounded⟩
  have f : (forIn [:n] (#[],lows) (one k)).run ⟨b,o⟩ =
      some (assemble k 0 qs (#[],lows),⟨b,e⟩) := by
    rw [Std.Legacy.Range.forIn_eq_forIn_range',← count]
    simpa only [Std.Legacy.Range.size,Nat.add_sub_cancel,Nat.div_one,Nat.sub_zero] using parse
  simp only [rice,StateT.run_bind,low,Option.bind_eq_bind,Option.bind,f,pad,endAt]

theorem decode (live : 0 < n ∧ n ≤ 256)
    (mode : (bits 8).run s = some (tag,u)) (tagged : 97 ≤ tag ∧ tag ≤ 128)
    (run : (rice n (tag-97)).run u = some (out,t)) :
    (column n).run s = some (out,t) := by
  have small : ¬ tag ≤ 32 := by omega
  have large : ¬ tag < 97 := by omega
  simp only [column,guard,live,true_and,ite_true,pure_bind,StateT.run_bind,mode,
    Option.bind_eq_bind,Option.bind,tagged.2,small,large,ite_false]
  exact run

theorem accepted (live : 0 < n ∧ n ≤ 256) (width : k ≤ 31)
    (mode : (bits 8).run s = some (97+k,u))
    (low : (fixed n k false).run u = some (lows,⟨b,8*p⟩))
    (size : lows.size = n) (small : Bounded lows k)
    (room : p ≤ b.size) (scan : RiceWindow.Scan b (8*p) 0 p 0 qs e)
    (count : qs.length = n) (safe : ∀ q ∈ qs, Ok k q)
    (pad : e%8 = 0 ∨ ((b.data[e/8]?.getD 0).toNat >>> (e%8)) = 0)
    (tail : Tail k (assemble k 0 qs (#[],lows))
      ⟨b,8*(p+((qs.map RiceWindow.used).sum+7)/8)⟩ out t) :
    (column n).run s = some (out,t) ∧ out.size = n ∧ Bounded out 32 := by
  obtain ⟨stream,align⟩ := RiceWindow.finish room scan pad
  obtain ⟨run,nrows,bounds⟩ := body width low size small stream count safe align tail
  refine ⟨decode live mode (by omega) ?_,nrows,bounds⟩
  rw [Nat.add_sub_cancel_left]
  exact run

end
end RiceColumn
