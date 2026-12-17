import CatalogNorm

/-! OBNX with the independent catalog pin and embedded registry digest. -/
namespace CatalogWire
open HashDependencies (Digest)
open JointInputs (History u32)
open TileMap (locate k)
open ModelImage (Image digits Enrolled)
open EmbeddingPaths (Pin pinned)
open ExpansionMasks (octets byte)
open PlaneBounds (Norm)
open CatalogNorm (valid widths)
noncomputable section

set_option maxHeartbeats 850000
set_option exponentiation.threshold 512
set_option maxRecDepth 8192

variable {x : Image} {db : History} {m pin inv : Digest}

abbrev Key := Fin 336 × ℕ
abbrev Bounds := Fin 336 → Fin 8 → Norm

def count (x : Image) (i : Fin 336) := digits x (locate i).role

def block (x : Image) (i : Fin 336) := (List.range (count x i)).map (Prod.mk i)

def order (x : Image) := (List.finRange 336).flatMap (block x)

def width (j : Key) := k (locate j.1).role

theorem member {j : Key} : j ∈ order x ↔ j.2 < count x j.1 := by
  rcases j with ⟨i,a⟩
  simp [order,block,List.mem_finRange]

theorem total (model : Enrolled db inv m x) : (order x).length ≤ 336*8 := by
  rw [order,List.length_flatMap]
  have h := List.sum_le_length_nsmul ((List.finRange 336).map (fun i => (block x i).length)) 8
  simpa only [List.length_map,List.length_finRange,smul_eq_mul] using h (by
    intro n e
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp e
    simpa only [block,count,List.length_map,List.length_range] using (model.shape (locate i).role).2)

def headBits (m : Digest) (len : ℕ) :=
  JointPrefix.ascii "OBNX" ++ octets [1,0,0,0] ++
    TranscriptHistory.u64 (64+9*len) ++ List.ofFn m

def entry (p : Norm) := byte p.top ++ (u32 p.one ++ u32 p.squared)

def number (w : List Bool) := (BitVec.ofBoolListLE w).toNat

def triple (bs : List Bool) : Norm :=
  ⟨number (bs.take 8),number ((bs.drop 8).take 32),number ((bs.drop 40).take 32)⟩

instance (k : ℕ) (n : Norm) : Decidable (valid k n) := by
  unfold valid
  infer_instance

def walk : List Key → List Bool → Option (List (Key × Norm))
  | [], bs => if bs.isEmpty then some [] else none
  | j::js, bs =>
    if bs[71]?.isNone then none else
    let n := triple bs
    if valid (width j) n then List.cons (j,n) <$> walk js (bs.drop 72) else none

def decode (x : Image) (m : Digest) (bs : List Bool) :=
  let keys := order x
  if bs.take 640 = headBits m keys.length then walk keys (bs.drop 640) else none

def body (js : List Key) (f : Key → Norm) := js.flatMap (fun j => entry (f j))

def encode (x : Image) (m : Digest) (f : Key → Norm) :=
  headBits m (order x).length ++ body (order x) f

theorem length (p : Norm) : (entry p).length = 72 := by
  simp only [entry,u32,byte,List.length_append,List.length_ofFn]

theorem header (m : Digest) (n : ℕ) : (headBits m n).length = 640 := by
  simp only [headBits,TranscriptHistory.u64,List.length_append,List.length_ofFn]
  decide +kernel

theorem frame (x : Image) (m : Digest) (f : Key → Norm) :
    (encode x m f).length = 8*(80+9*(order x).length) := by
  have payload (xs : List Key) : (body xs f).length = 72*xs.length := by
    induction xs with
    | nil => rfl
    | cons h t ih =>
      change (entry (f h) ++ body t f).length = _
      rw [List.length_append,length,ih,List.length_cons]
      omega
  rw [encode,List.length_append,header,payload]
  omega

theorem piece {n : Norm} {w : ℕ} (ok : valid w n) (tail : List Bool) :
    triple (entry n ++ tail) = n := by
  obtain ⟨m,a,q,_⟩ := widths ok
  have b : (byte n.top).length = 8 := List.length_ofFn
  have o : (u32 n.one).length = 32 := List.length_ofFn
  have z : (u32 n.squared).length = 32 := List.length_ofFn
  have p := JointFields.number (n := 8) m
  have r := JointFields.number (n := 32) (v := n.one) (by omega)
  have s := JointFields.number (n := 32) (v := n.squared) (by omega)
  have first : (entry n ++ tail).take 8 = byte n.top := by
    rw [entry,List.append_assoc,← b,List.take_left]
  have next : (entry n ++ tail).drop 8 = u32 n.one ++ (u32 n.squared ++ tail) := by
    rw [entry,List.append_assoc,← b,List.drop_left,List.append_assoc]
  have last : (entry n ++ tail).drop 40 = u32 n.squared ++ tail := by
    rw [show 40=8+32 by rfl,← List.drop_drop,next,← o,List.drop_left]
  unfold triple number
  rw [first,next,last]
  have one (bs : List Bool) : (u32 n.one ++ bs).take 32 = u32 n.one := by
    rw [← o,List.take_left]
  have sq : (u32 n.squared ++ tail).take 32 = u32 n.squared := by
    rw [← z,List.take_left]
  rw [one,sq]
  unfold byte u32
  rw [p,r,s]

theorem restore (js : List Key) (f : Key → Norm) (ok : ∀ j ∈ js, valid (width j) (f j)) :
    walk js (body js f) = some (js.map fun j => (j,f j)) := by
  induction js with
  | nil => rfl
  | cons j js ih =>
    have h := ok j (List.mem_cons_self ..)
    have ready : 71 < (entry (f j) ++ body js f).length := by
      rw [List.length_append,length]; omega
    change walk (j::js) (entry (f j) ++ body js f) = _
    rw [walk,List.getElem?_eq_getElem ready]
    dsimp only [Option.isNone]
    simp only [Bool.false_eq_true,↓reduceIte,piece h]
    rw [ite_eq_left h,← length (f j),List.drop_left,ih (fun u m => ok _ (List.mem_cons_of_mem _ m))]
    rfl

theorem decoded (f : Key → Norm) (ok : ∀ j ∈ order x, valid (width j) (f j)) :
    decode x m (encode x m f) = some ((order x).map fun j => (j,f j)) := by
  dsimp only [decode,encode]
  rw [← header m (order x).length,List.take_left,List.drop_left,ite_eq_left rfl,restore _ _ ok]

def norms (q : Bounds) (j : Key) := q j.1 ⟨j.2%8,Nat.mod_lt _ (by decide)⟩

def blank : Norm := ⟨0,0,0⟩

def select (data : List (Key × Norm)) : Bounds := fun i a =>
  ((data.find? (fun p => decide (p.1 = (i,a.val)))).map Prod.snd).getD blank

def fill (x : Image) (q : Bounds) := (order x).map fun j => (j,norms q j)

structure Exact (x : Image) (q : Bounds) : Prop where
  bounded : ∀ i a, valid (k (locate i).role) (q i a)
  zero : ∀ i a, count x i ≤ a.val → q i a = blank

theorem restoreAll {q : Bounds} (exactly : Exact x q) : select (fill x q) = q := by
  funext i a
  unfold select fill
  simp only [List.find?_map,Function.comp_def]
  cases h : (order x).find? (fun j => decide (j = (i,a.val))) with
  | none =>
    have out := List.find?_eq_none.mp h (i,a.val)
    have late : count x i ≤ a.val := Nat.le_of_not_gt fun early =>
      out (member.mpr early) (by simp)
    exact (exactly.zero i a late).symm
  | some j =>
    have found := List.find?_some h
    have same : j = (i,a.val) := of_decide_eq_true found
    subst j
    simp [norms,Nat.mod_eq_of_lt a.isLt]

theorem checked {q : Bounds} {bs : List Bool} (clean : ¬ AuthenticatedGraph.Alias db)
    (registered : Pin db pin (encode x m (norms q))) (exactly : Exact x q)
    (observed : Pin db pin bs) :
    decode x m bs = some (fill x q) ∧ select (fill x q) = q := by
  rw [pinned clean observed registered]
  exact ⟨decoded _ (fun j _ => exactly.bounded j.1 _),restoreAll exactly⟩

end
end CatalogWire
