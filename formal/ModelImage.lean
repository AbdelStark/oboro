import TileMap

/-! Binding the frozen OBLR image to the anchors used at the OBIC
and OBIO boundaries. All wire offsets are in bytes. -/
namespace ModelImage
open TileMap
open HashDependencies (Digest)
open JointInputs (History)
open EmbeddingPaths (Pin pinned)
open ExpansionMasks (octets)
open CanonicalPanels (Anchor Recorded)
open FrozenDecoder (Source)
noncomputable section

set_option maxHeartbeats 850000
set_option exponentiation.threshold 512
set_option maxRecDepth 8192

abbrev Image := Fin (8*569653) → Bool
variable {db : History} {x y : Image} {m inventory : Digest} {s : Role} {t : Tile}

def read (x : Image) (pos n : ℕ) (fits : 8*pos+n ≤ 8*569653) : Fin n → Bool :=
  fun i => x ⟨8*pos+i.val,by omega⟩

def number (x : Image) (pos n : ℕ) (fits : 8*pos+n ≤ 8*569653) : Fin (2^n) :=
  let v := BitVec.ofBoolListLE (List.ofFn (read x pos n fits))
  ⟨v.toNat,by simpa only [v,List.length_ofFn] using v.isLt⟩

theorem field (pos n : ℕ) (fits : 8*pos+n ≤ 8*569653) :
    ((List.ofFn x).drop (8*pos)).take n = List.ofFn (read x pos n fits) := by
  apply List.ext_getElem
  · rw [List.length_take,List.length_drop,List.length_ofFn,List.length_ofFn]
    omega
  · intro j h k
    rw [List.getElem_take,List.getElem_drop,List.getElem_ofFn,List.getElem_ofFn]
    rfl

theorem pinnedImage (clean : ¬ AuthenticatedGraph.Alias db)
    (a : Pin db m (List.ofFn x)) (b : Pin db m (List.ofFn y)) : x = y :=
  List.ofFn_injective (pinned clean a b)

def header := JointPrefix.ascii "OBLR" ++ octets [1,0,0,0] ++
  List.ofFn fun i : Fin 64 => (569653-16 : ℕ).testBit i.val

def embeddingRaw (x : Image) : Digest := read x 16 512 (by decide)
def embeddingRoot (x : Image) : Digest := read x 80 512 (by decide)

def norm (x : Image) (i : Fin 65) := read x (144+8192*i.val) 65536 (by omega)
def gamma (x : Image) (i : Fin 65) (j : Fin 4096) : Bf16Grid.Word :=
  number x (144+8192*i.val+2*j.val) 16 (by omega)

theorem gammaWord (x : Image) (i : Fin 65) (j : Fin 4096) :
    (gamma x i j).val =
      (BitVec.ofBoolListLE (((List.ofFn (norm x i)).drop (16*j.val)).take 16)).toNat := by
  unfold gamma number
  dsimp only
  apply congrArg (fun l : List Bool => (BitVec.ofBoolListLE l).toNat)
  apply List.ext_getElem
  · simp only [List.length_ofFn,List.length_take,List.length_drop]
    omega
  · intro l a b
    rw [List.getElem_ofFn,List.getElem_take,List.getElem_drop,List.getElem_ofFn]
    unfold norm read
    apply congrArg x
    exact Fin.ext (by simp only; omega)

theorem descriptor (s : Role) : base s + 69 ≤ 569653 := by
  have a := region ⟨s,⟨0,by have := sizes s; omega⟩⟩
  simp only at a
  omega

def raw (x : Image) (s : Role) : Digest :=
  read x (base s) 512 (by have := descriptor s; omega)

def exponent (x : Image) (s : Role) :=
  number x (base s+64) 32 (by have := descriptor s; omega)

def digits (x : Image) (s : Role) :=
  (number x (base s+68) 8 (by have := descriptor s; omega)).val

def root (x : Image) (t : Tile) : Digest :=
  read x (rootAt t) 512 (by have := region t; omega)

def anchor (x : Image) (t : Tile) : Anchor :=
  ⟨root x t,raw x t.role,exponent x t.role,identifier t,first t⟩

def domain := JointPrefix.ascii "OBORO-llama31-8b-instruct-4699cc75-tensors-v1"

def packed (xs : List Digest) := xs.flatMap List.ofFn

def manifest (x : Image) (ns : Fin 65 → Digest) :=
  domain ++ (List.ofFn (embeddingRaw x) ++
    (packed (List.ofFn ns) ++ packed (List.ofFn (raw x))))

theorem packedSize (xs : List Digest) : (packed xs).length = 512*xs.length := by
  induction xs with
  | nil => rfl
  | cons h t ih =>
    change (List.ofFn h ++ packed t).length = _
    rw [List.length_append,List.length_ofFn,ih,List.length_cons]
    omega

theorem packedEqual (xs ys : List Digest) (eq : packed xs = packed ys) : xs = ys := by
  induction xs generalizing ys with
  | nil => have := packedSize ys; rw [← eq] at this
           exact (List.eq_nil_of_length_eq_zero (by change 0 = 512*ys.length at this; omega)).symm
  | cons h t ih =>
    cases ys with
    | nil =>
      have := packedSize (h::t)
      rw [eq,List.length_cons] at this
      change 0 = 512*(t.length+1) at this
      omega
    | cons h' t' =>
      change List.ofFn h ++ packed t = List.ofFn h' ++ packed t' at eq
      obtain ⟨a,b⟩ := List.append_inj eq (by simp only [List.length_ofFn])
      rw [List.ofFn_injective a,ih _ b]

theorem manifestSize (x : Image) (ns : Fin 65 → Digest) :
    (manifest x ns).length = 8*(45+291*64) := by
  simp only [manifest,List.length_append,packedSize,List.length_ofFn]
  decide +kernel

/-- This frozen subset uses three digit bits at every slot. The
registry digest and the unsalted inventory are separate public pins. -/
structure Enrolled (db : History) (inventory m : Digest) (x : Image) : Prop where
  bytes : Pin db m (List.ofFn x)
  version : List.ofFn (read x 0 128 (by decide)) = header
  finite : ∀ i j, Bf16Grid.exponent (gamma x i j) ≠ 255
  shape : ∀ s, 5 ≤ digits x s ∧ digits x s ≤ 8
  grid : ∀ s, ∃ g, g ≤ 260 ∧ digits x s ≤ 1+(260-g)/7 ∧
    (exponent x s).val = ScannedRows.exponentBits g
  tensors : ∃ ns, (∀ i, Pin db (ns i) (List.ofFn (norm x i))) ∧ Pin db inventory (manifest x ns)

/-- Two independent enrollments may salt all 337 roots differently. -/
theorem weights {m' : Digest} (clean : ¬ AuthenticatedGraph.Alias db)
    (a : Enrolled db inventory m x) (b : Enrolled db inventory m' y) :
    embeddingRaw x = embeddingRaw y ∧ gamma x = gamma y ∧ raw x = raw y := by
  obtain ⟨ns,rows,h⟩ := a.tensors
  obtain ⟨ns',rows',h'⟩ := b.tensors
  have eq := pinned clean h h'
  unfold manifest at eq
  have root := (List.append_inj eq rfl).2
  obtain ⟨i,rest⟩ := List.append_inj root (by simp only [List.length_ofFn])
  obtain ⟨l,r⟩ := List.append_inj rest (by simp only [packedSize,List.length_ofFn])
  have : ns = ns' := List.ofFn_injective (packedEqual _ _ l)
  subst ns'
  refine ⟨List.ofFn_injective i,?_,List.ofFn_injective (packedEqual _ _ r)⟩
  funext u v
  apply Fin.ext
  rw [gammaWord,gammaWord,pinned clean (rows u) (rows' u)]

def slot (t : Tile) : Fin (2^32) := ⟨t.role.val,by omega⟩
def atRow (t : Tile) : Fin (2^32) := ⟨offset t,(extent t).2.2.2⟩

def anchors (x : Image) (i : Fin 336) := anchor x (locate i)

def route : IndexedParser.SourceId := fun i => identifier (locate i)

theorem routing (x : Image) : CanonicalPanels.sourceIds (anchors x) = route := rfl

theorem sources {i j : Fin 336} {v w : Fin 4} (eq : route i + v.val = route j + w.val) :
    i = j ∧ v = w := by
  obtain ⟨h,rfl⟩ := distinct eq
  have := congrArg index h
  rw [right,right] at this
  exact ⟨this,rfl⟩

structure Shape (x : Image) (t : Tile) (a : Source) : Prop where
  height : a.rows = rows t
  inner : a.k = k t.role
  bits : a.width = width t.role
  bottom : a.low = low t
  top : a.high = high t
  planes : a.digits = digits x t.role

theorem dimensions {a : Source} (reg : Enrolled db inventory m x) (h : Shape x t a) :
    1024 ≤ a.rows ∧ 4096 ≤ a.k ∧ 5 ≤ a.digits ∧ a.digits ≤ 8 ∧
    2^(a.width-1) < a.k ∧ a.k ≤ 2^a.width ∧ a.low + a.width = 18 ∧
    a.low+a.high = rowBits t ∧ (anchor x t).first = 3+a.high ∧
    stride t.role = 2^(28-(a.width+3)) := by
  rw [h.height,h.inner,h.bits,h.bottom,h.top,h.planes]
  obtain ⟨a,b⟩ := reg.shape t.role
  obtain ⟨_,_,p,q,r,w⟩ := pitch t.role a b
  refine ⟨(extent t).1,r,a,b,p,q,?_,(dyadic t).2.2.2.1,rfl,w⟩
  unfold low width
  split <;> decide

open RequestBindings (Bound)
open JointInputs (Bytes Request)

theorem fixed {m' q q' : Digest} {i j : Fin 336} {g g' : Fin 32}
    {tokens tokens' : List ℕ} {a a' : Source} {r : Request} {b b' : Bytes}
    (clean : ¬ AuthenticatedGraph.Alias db)
    (e : Enrolled db inventory m x) (e' : Enrolled db inventory m' y)
    (p : Recorded a (anchors x i) db r b) (p' : Recorded a' (anchors y j) db r b')
    (small : r.count ≤ 32)
    (caller : Bound db p.context m q (slot (locate i)) (atRow (locate i)) g tokens)
    (again : Bound db p'.context m' q' (slot (locate j)) (atRow (locate j)) g' tokens') :
    x = y ∧ i = j ∧ anchors x i = anchors y j ∧
    q = q' ∧ g = g' ∧ tokens = tokens' := by
  obtain ⟨rfl,h,z,v,l,w⟩ := RequestBindings.shared clean p p' small caller again
  have same := pinnedImage clean e.bytes e'.bytes
  have pos := byOffset (t := locate i) (u := locate j)
    (Fin.ext (congrArg (fun z : Fin (2^32) => z.val) z)) (congrArg (fun z : Fin (2^32) => z.val) v)
  have ij := congrArg index pos
  rw [right,right] at ij
  exact ⟨same,ij,by rw [same,ij],h,l,w⟩

open RowBindings (Index)
open JointPrefix (zeros)

abbrev Weight (t : Tile) := Index (zeros (high t)).length →
  Index (zeros (low t)).length → Index (width t.role) → PlaneBounds.Pair

def source (x : Image) (t : Tile) (w : Weight t) : Source :=
  ⟨low t,high t,width t.role,k t.role,rows t,digits x t.role,w⟩

theorem installed (x : Image) (t : Tile) (w : Weight t) : Shape x t (source x t w) :=
  ⟨rfl,rfl,rfl,rfl,rfl,rfl⟩

/-- Only metadata occurs in the hashed payload. The registrar
still has to produce the actual table and open its salted root. -/
theorem preimage {a : Source} (h : Shape x t a) (w : Weight t) :
    CanonicalPanels.payload a (anchor x t) =
      CanonicalPanels.payload (source x t w) (anchor x t) := by
  unfold CanonicalPanels.payload
  rw [h.height,h.inner,h.bottom,h.planes]
  rfl

end
end ModelImage
