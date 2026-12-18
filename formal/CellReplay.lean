import CellStream
import PathReplay

/-! Compact transport and the complete little-endian VZP leaf preimages.
The same compact cells go to the opening and the hash tape. -/
namespace CellReplay
open M31Tower (F p)
open CompactCells (Segment payload part)
open FieldStream (put Block Tape)
open CellStream (word unpack Shape Column)
open ChallengeFrames (digest)
open ChallengeReplay (key log)
open WireOctets (view)
open OracleAddress (Address)
open FieldPrefix (Digest)
open JointInputs (History)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {m n h r : ℕ} {b : ByteArray} {xs : Array ℕ}
    {s : Shape} {k : ℕ} {db : History}

def cells (n : ℕ) (b : ByteArray) (i : Fin n) : F := word b i.val

theorem canonical (ok : unpack n b = some xs) (i : Fin n) :
    (cells n b i).val = word b i.val := by
  have bound : word b i.val < p := ((CellStream.decoded ok).2.2.2 i).2
  rw [cells,ZMod.val_natCast,Nat.mod_eq_of_lt bound]

theorem packed (ok : unpack n b = some xs) : view b = payload (cells n b) := by
  obtain ⟨_,sz,pad,valid⟩ := CellStream.decoded ok
  have len : (BaseColumns.pack 31 (cells n b)).length = n*31 := List.length_ofFn
  have room := (CompactCells.aligned (n*31)).2
  unfold payload
  apply List.ext_getElem
  · rw [WireOctets.size,sz,List.length_append,len,List.length_replicate]
    omega
  intro i hi _
  rw [WireOctets.get]
  by_cases lt : i < n*31
  · rw [List.getElem_append_left (by omega : i < (BaseColumns.pack 31 (cells n b)).length)]
    let j : Fin (n*31) := ⟨i,lt⟩
    let q := finProdFinEquiv.symm j
    have pos : q.2.val + 31*q.1.val = i := congrArg Fin.val (finProdFinEquiv.apply_symm_apply j)
    simp only [BaseColumns.pack,List.getElem_ofFn]
    change _ = (cells n b q.1).val.testBit q.2.val
    rw [canonical ok,(CellStream.read (valid q.1).2).atBit _ q.2.isLt]
    congr 1
    omega
  · rw [List.getElem_append_right (by omega : (BaseColumns.pack 31 (cells n b)).length ≤ i),
      List.getElem_replicate]
    rw [WireOctets.size,sz] at hi
    have x := pad.atBit (i-n*31) (by change _ < CompactCells.pad (n*31); omega)
    rw [show n*31 + (i-n*31) = i by omega] at x
    simpa using x.symm

theorem body {v : Fin s.rows → F} (ok : ∀ i, s.restore xs k i.val = (v i).val) :
    view (CellStream.body s xs k) = BaseColumns.pack 32 v := by
  have size : (CellStream.body s xs k).size = s.rows * 4 := by
    simp [CellStream.body,ByteArray.size]
  apply List.ext_getElem
  · rw [WireOctets.size,size,BaseColumns.pack,List.length_ofFn]
    omega
  intro i hi _
  rw [WireOctets.get,BitWindow.bit]
  rw [WireOctets.size,size] at hi
  let a : Fin (s.rows*32) := ⟨i,by omega⟩
  let q := finProdFinEquiv.symm a
  have pos : q.2.val + 32*q.1.val = i := congrArg Fin.val (finProdFinEquiv.apply_symm_apply a)
  have tail : q.2.val < 32 := q.2.isLt
  have get : (CellStream.body s xs k).data[i/8]? =
      some ((s.restore xs k (i/8/4) >>> (8*(i/8%4))).toUInt8) := by
    have room : i/8 < s.rows*4 := by omega
    simp [CellStream.body,room]
  simp only [get,BaseColumns.pack,List.getElem_ofFn]
  change ((s.restore xs k (i/8/4) >>> (8*(i/8%4))) % 2^8).testBit (i%8) =
    (v q.1).val.testBit q.2.val
  rw [Nat.testBit_mod_two_pow,decide_eq_true (by omega : i%8 < 8),Bool.true_and,
    Nat.testBit_shiftRight,show i/8/4 = q.1.val by omega,ok q.1]
  congr 1
  omega

theorem address {src j : ℕ} {salt : Block} {v : Fin s.rows → F}
    (depth : s.high ≤ 18) (height : s.height ≤ 8)
    (ok : ∀ i, s.restore xs k i.val = (v i).val) :
    OracleAddress.wire (key (CellStream.leaf src s.rows j salt (CellStream.body s xs k))) =
      ReachableColumns.salted (ColumnCells.u32 src) (ColumnCells.u32 s.rows)
        (ColumnCells.u64 j) (digest salt) (BaseColumns.pack 32 v) := by
  have small : s.rows ≤ 8 * 2^18 :=
    Nat.mul_le_mul height (Nat.pow_le_pow_right (by decide) depth)
  have size : (CellStream.leaf src s.rows j salt (CellStream.body s xs k)).size < 2^64 := by
    have tag : "OBORO-VZP1".toUTF8.size = 10 := by decide +kernel
    simp only [CellStream.leaf,ByteArray.size_append,salt.property,tag,FieldStream.put_size]
    have cells_size : (CellStream.body s xs k).size = s.rows * 4 := by
      simp [CellStream.body,ByteArray.size]
    omega
  have zero : view (put 38 0) = ReachableColumns.zeroes := by decide +kernel
  rw [ChallengeReplay.at_key size]
  simp only [CellStream.leaf,WireOctets.append,zero,body ok,ChallengeFrames.block,
    WireOctets.stored,ReachableColumns.salted,ReachableColumns.vzp,List.append_assoc]
  rfl

def layout (a : BaseColumns.Shape h) : Shape := ⟨h,a.height,a.digits,a.occupied⟩

theorem restore (a : BaseColumns.Shape h) (ok : unpack (m*(layout a).sent) b = some xs)
    (col : Fin m) (i : a.Physical) :
    (layout a).restore xs col.val i.val =
      (a.cell (part (cells (m*(layout a).sent) b) col) i).val := by
  let q : Fin a.height × Fin (2^h) := finProdFinEquiv.symm i
  have high : i.val / 2^h = q.1.val := rfl
  have low : i.val % 2^h = q.2.val := rfl
  simp only [Shape.restore,layout,high,low,BaseColumns.Shape.cell]
  by_cases live : q.1.val < a.digits ∧ q.2.val < a.occupied
  · rw [ite_eq_left live,dite_eq_left live]
    let j : a.Sent := finProdFinEquiv (⟨q.1.val,live.1⟩,⟨q.2.val,live.2⟩)
    let w := finProdFinEquiv (col,j)
    have off : col.val * (layout a).sent + (q.1.val*a.occupied + q.2.val) = w.val := by
      change col.val*(a.digits*a.occupied)+(q.1.val*a.occupied+q.2.val) =
        q.2.val+a.occupied*q.1.val+a.digits*a.occupied*col.val
      ac_rfl
    have read := ((CellStream.decoded ok).2.2.2 w).1
    change xs[col.val*(layout a).sent + (q.1.val*a.occupied + q.2.val)]?.getD 2147483647 =
      (cells (m*(layout a).sent) b w).val
    rw [off,read]
    exact (canonical ok w).symm
  · rw [ite_eq_right live,dite_eq_right live,ZMod.val_zero]

def join : List Block → ByteArray
  | [] => ByteArray.empty
  | b::bs => b.val ++ join bs

theorem blocks (ls : List Block) : view (join ls) = (ls.map digest).flatMap List.ofFn := by
  induction ls with
  | nil => rfl
  | cons a xs ih => rw [join,WireOctets.append,ChallengeFrames.block,ih,List.map_cons,List.flatMap_cons]

variable {src : ℕ} {root : Block} {raw : List ℕ}
    {cs : Fin m → Column} {todo : List Block} {leaves l : Tape}

def wire (todo : List Block) (cs : Fin m → Column) (b : ByteArray) :=
  join todo ++ (join (List.ofFn fun i => (cs i).salt) ++ b)

def data (todo : List Block) (cs : Fin m → Column) (r : ℕ) (b : ByteArray) :
    Segment todo.length m r :=
  ⟨fun i => digest (todo.get i),fun i => digest (cs i).salt,cells (m*r) b⟩

theorem sibling_order (todo : List Block) :
    todo.map digest = List.ofFn (fun i => digest (todo.get i)) := by
  have eq := List.map_ofFn (g := digest) (f := todo.get)
  rw [List.ofFn_get] at eq
  exact eq

theorem transport (ok : unpack (m*r) b = some xs) (todo : List Block) (cs : Fin m → Column) :
    CompactCells.decode todo.length m r (view (wire todo cs b)) = some (data todo cs r b) := by
  apply CompactCells.partition.mpr
  rw [wire,WireOctets.append,WireOctets.append,blocks,blocks,packed ok,
    sibling_order,List.map_ofFn]
  rfl

theorem accepted (a : BaseColumns.Shape h) (seen : log leaves ⊆ db) (sub : log l ⊆ db)
    (ok : CellStream.check (layout a) src n root raw todo cs b leaves l = some ()) :
    CompactPaths.Accepted db src n (digest root) (FoldStream.plan raw)
      (fun i => (cs i).index) a.cell (view (wire todo cs b))
        (data todo cs (a.digits*a.occupied) b) := by
  obtain ⟨_,depth,height,words,read,path,rfl⟩ := CellStream.confirmed ok
  refine PathReplay.accepted (src := src) (r := a.digits*a.occupied) (m := m)
    (d := a.height * 2^h) (js := fun i => (cs i).index) (restore := a.cell)
    (a := data todo cs (a.digits*a.occupied) b) (hs := fun i => (cs i).hash)
    (transport (r := a.digits*a.occupied) read todo cs) (sibling_order todo) ?_ sub path
  intro i
  let msg := CellStream.leaf src (layout a).rows (cs i).index (cs i).salt
    (CellStream.body (layout a) words i.val)
  have record : (msg,(cs i).hash) ∈ CellStream.calls (layout a) src words cs :=
    List.mem_ofFn.mpr ⟨i,rfl⟩
  have bound : (key msg,digest (cs i).hash) ∈ db :=
    seen (List.mem_map.mpr ⟨(msg,(cs i).hash),record,rfl⟩)
  exact ⟨key msg,bound,address (src := src) (j := (cs i).index) (salt := (cs i).salt)
    (s := layout a) (xs := words) (k := i.val)
    (v := a.cell (part (cells (m*(layout a).sent) b) i)) depth height
    (restore a read i)⟩

def folded : BaseColumns.Shape 8 := ⟨1,1,256,le_rfl,by decide,by decide⟩

theorem full : folded.cell = id := by
  funext v i
  let q : Fin 1 × Fin (2^8) := finProdFinEquiv.symm i
  have live : q.1.val < folded.digits ∧ q.2.val < folded.occupied := ⟨q.1.isLt,q.2.isLt⟩
  dsimp only [BaseColumns.Shape.cell,folded]
  split
  · exact congrArg v (finProdFinEquiv.apply_symm_apply i)
  next dead => exact (dead live).elim

theorem successor (seen : log leaves ⊆ db) (sub : log l ⊆ db)
    (ok : CellStream.check (layout folded) src n root raw todo cs b leaves l = some ()) :
    CompactPaths.Accepted db src n (digest root) (FoldStream.plan raw)
      (fun i => (cs i).index) (id : (Fin (16*16) → F) → (Fin (16*16) → F))
        (view (wire todo cs b)) (data todo cs (16*16) b) := by
  have h := accepted folded seen sub ok
  rw [full] at h
  exact h

end
end CellReplay
