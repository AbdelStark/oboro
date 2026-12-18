import RiceColumn
import PatchBitmap

/-! A packed block reads columns in order. The receiver writes one
signed word per live row at that column of a row-major array. -/
namespace BlockMatrix
open PackingWire
section
set_option maxHeartbeats 620000
set_option maxRecDepth 8192

variable {b : ByteArray} {i j k v n p q e o tag w c d r h a : Nat} {s t u : Cursor}
  {z : Array Nat} {x y : Array Int}


theorem raw (live : 0 < n ∧ n ≤ 256)
    (mode : (bits 8).run s = some (d,u)) (width : d ≤ 32)
    (read : (fixed n d).run u = some (z,t)) :
    (column n).run s = some (z,t) := by
  have cap : d ≤ 128 := by omega
  simp only [column,guard,live,true_and,ite_true,pure_bind,StateT.run_bind,mode,
    Option.bind_eq_bind,Option.bind,cap,width]
  exact read

theorem zeros (live : 0 < n ∧ n ≤ 256) (mode : (bits 8).run s = some (0,u)) :
    (column n).run s = some (Array.replicate n 0,u) :=
  raw live mode (by decide) FixedPacking.zero

theorem packed (live : 0 < n ∧ n ≤ 256)
    (mode : (bits 8).run s = some (d,⟨b,8*o⟩))
    (trace : UnpackTrace.Tail b o e d n n z a k p 0) (room : e ≤ b.size)
    (bytes : e = (FixedPacking.atRow (8*o) d n+7)/8)
    (pos : 0 < d) (width : d ≤ 32) (peak : a.testBit (d-1) = true) :
    (column n).run s = some (z,⟨b,8*e⟩) :=
  raw live mode width (UnpackTrace.accepted trace room bytes pos width fun _ => peak)

def height (rows block : Nat) := min 256 (rows-256*block)

theorem live (block : h < (r+255)/256) :
    0 < height r h ∧ height r h ≤ 256 := by unfold height; omega

theorem address (col : c < w) (pos : i < height r h) :
    h*(256*w)+i*w+c = (h*256+i)*w+c ∧ (h*256+i)*w+c < r*w := by
  have row : h*256+i+1 ≤ r := by unfold height at pos; omega
  have := Nat.mul_le_mul_right w row
  rw [Nat.add_mul,Nat.one_mul] at this
  refine ⟨?_,by omega⟩
  rw [Nat.add_mul,Nat.mul_assoc]

/-- Move a decoded signed column into a block of row-major words. -/
def store (h w c : Nat) (z : Array Nat) : Nat → Nat → Array Int → Array Int
  | 0,_,xs => xs
  | n+1,i,xs => store h w c z n (i+1) (xs.setIfInBounds
      (h*(256*w)+i*w+c) (signed (z[i]?.getD 0)))

def put (h w c : Nat) (z : Array Nat) (i : Nat) (xs : Array Nat) :
    Read (ForInStep (Array Nat)) :=
  pure (.yield (xs.setIfInBounds ((h*256+i)*w+c) (z[i]?.getD 0)))

theorem stride (col : c < w) (size : z.size = height r h)
    (len : x.size = r*w) (range : i+n = z.size) :
    (forIn (List.range' i n) (x.map zigzag) (put h w c z)).run s =
      some ((store h w c z n i x).map zigzag,s) ∧
    (store h w c z n i x).size = r*w := by
  induction n generalizing i x with
  | zero => rw [List.range'_zero,List.forIn_nil,store]; exact ⟨rfl,len⟩
  | succ n ih =>
    have addr := address (r := r) (h := h) (i := i) col (by omega)
    rw [List.range'_succ,List.forIn_cons,put,pure_bind,store]
    let next := x.setIfInBounds (h*(256*w)+i*w+c) (signed (z[i]?.getD 0))
    have hnext : next.size = r*w := by rw [Array.size_setIfInBounds,len]
    have eq : next.map zigzag =
        (x.map zigzag).setIfInBounds ((h*256+i)*w+c) (z[i]?.getD 0) := by
      unfold next
      rw [Array.map_setIfInBounds,rank_word,addr.1]
    have res := ih (i := i+1) hnext (by omega)
    rw [eq] at res
    exact res

def readColumn (h w n c : Nat) (a : Array Nat) : Read (ForInStep (Array Nat)) := do
  let z ← column n
  let result ← forIn [:n] a (put h w c z)
  return .yield result

theorem single (col : c < w) (len : x.size = r*w)
    (read : (column (height r h)).run s = some (z,t)) (size : z.size = height r h) :
    (readColumn h w (height r h) c (x.map zigzag)).run s =
      some (.yield ((store h w c z (height r h) 0 x).map zigzag),t) ∧
    (store h w c z (height r h) 0 x).size = r*w := by
  obtain ⟨loop,length⟩ := stride (s := t) (i := 0) (n := height r h) col size len (by omega)
  refine ⟨?_,length⟩
  have work : (forIn [:height r h] (x.map zigzag) (put h w c z)).run t =
      some ((store h w c z (height r h) 0 x).map zigzag,t) := by
    rw [Std.Legacy.Range.forIn_eq_forIn_range']
    simpa only [Std.Legacy.Range.size,Nat.add_sub_cancel,Nat.div_one,Nat.sub_zero] using loop
  simp only [readColumn,StateT.run_bind,read,Option.bind_eq_bind,Option.bind,work]
  rfl

/-- Only per-column acceptance is supplied. The assembly and cursor
of the matrix parser are consequences of this ordered trace. -/
inductive Columns (r w h : Nat) :
    Nat → Nat → Cursor → Array Int → Cursor → Array Int → Prop where
  | stop {c : Nat} {s : Cursor} {x : Array Int} : Columns r w h c 0 s x s x
  | next {c n : Nat} {s u t : Cursor} {x y : Array Int} {z : Array Nat}
      (read : (column (height r h)).run s = some (z,u)) (size : z.size = height r h)
      (rest : Columns r w h (c+1) n u (store h w c z (height r h) 0 x) t y) :
      Columns r w h c (n+1) s x t y

theorem across (tr : Columns r w h c n s x t y) (range : c+n = w)
    (len : x.size = r*w) :
    (forIn (List.range' c n) (x.map zigzag) (readColumn h w (height r h))).run s =
      some (y.map zigzag,t) ∧ y.size = r*w := by
  induction tr with
  | stop => rw [List.range'_zero,List.forIn_nil]; exact ⟨rfl,len⟩
  | @next c n s u t x y z read size _ ih =>
    obtain ⟨run,nrows⟩ := single (w := w) (c := c) (by omega) len read size
    rw [List.range'_succ,List.forIn_cons,StateT.run_bind,run]
    exact ih (by omega) nrows

def readBlock (r w h : Nat) (a : Array Nat) : Read (ForInStep (Array Nat)) := do
  let result ← forIn [:w] a (readColumn h w (height r h))
  return .yield result

theorem block (tr : Columns r w h 0 w s x t y) (len : x.size = r*w) :
    (readBlock r w h (x.map zigzag)).run s =
      some (.yield (y.map zigzag),t) ∧ y.size = r*w := by
  obtain ⟨loop,length⟩ := across tr (Nat.zero_add _) len
  refine ⟨?_,length⟩
  have work : (forIn [:w] (x.map zigzag) (readColumn h w (height r h))).run s =
      some (y.map zigzag,t) := by
    rw [Std.Legacy.Range.forIn_eq_forIn_range']
    simpa only [Std.Legacy.Range.size,Nat.add_sub_cancel,Nat.div_one,Nat.sub_zero] using loop
  rw [readBlock,StateT.run_bind,work]
  rfl

inductive Blocks (r w : Nat) :
    Nat → Nat → Cursor → Array Int → Cursor → Array Int → Prop where
  | stop {h : Nat} {s : Cursor} {x : Array Int} : Blocks r w h 0 s x s x
  | next {h n : Nat} {s u t : Cursor} {x y z : Array Int}
      (first : Columns r w h 0 w s x u z)
      (rest : Blocks r w (h+1) n u z t y) : Blocks r w h (n+1) s x t y

theorem down (tr : Blocks r w h n s x t y) (len : x.size = r*w) :
    (forIn (List.range' h n) (x.map zigzag) (readBlock r w)).run s =
      some (y.map zigzag,t) ∧ y.size = r*w := by
  induction tr with
  | stop => rw [List.range'_zero,List.forIn_nil]; exact ⟨rfl,len⟩
  | next first _ ih =>
    obtain ⟨run,nrows⟩ := block first len
    rw [List.range'_succ,List.forIn_cons,StateT.run_bind,run]
    exact ih nrows

theorem accepted (bounds : 0 < r ∧ r ≤ 8192 ∧ 0 < w ∧ w ≤ 15)
    (tr : Blocks r w 0 ((r+255)/256) s (Array.replicate (r*w) 0) t y) :
    (matrix r w).run s = some (y.map zigzag,t) ∧ y.size = r*w := by
  obtain ⟨loop,length⟩ := down tr (Array.size_replicate)
  refine ⟨?_,length⟩
  have work : (forIn [:(r+255)/256] (Array.replicate (r*w) 0) (readBlock r w)).run s =
      some (y.map zigzag,t) := by
    rw [Std.Legacy.Range.forIn_eq_forIn_range']
    rw [Array.map_replicate,show zigzag 0 = 0 by rfl] at loop
    simpa only [Std.Legacy.Range.size,Nat.add_sub_cancel,Nat.div_one,Nat.sub_zero] using loop
  simp only [matrix,guard,bounds,true_and,ite_true,pure_bind,StateT.run_bind]
  unfold readBlock readColumn height put at work
  rw [work]
  rfl

end
end BlockMatrix
