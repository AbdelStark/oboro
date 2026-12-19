import RootReplay
import SuffixGuard

/-! Restore all level-zero cells when reading only the live digit planes. -/
namespace DigitSuffix
open M31Tower (F E16)
open FrozenDecoder (table Reading)
open WeightBasis (sources placed matrix symbols)
open WeightRows (Manifest Files)
open ModelImage (Enrolled Image)
open HashDependencies (Digest)
open JointInputs (History)
open CausalEvaluation (Coordinates)
open PublicCircle (embed)
open BaseColumns (Shape)
open RowBindings (Index coded)
open OpeningReplay (Width)
open RootReplay (message registration)
open RootStream (build)
open QueryStream (Hash)
open FieldStream (Block)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {h k : ℕ} (a : Shape h)

abbrev kept := a.digits * 2^h

theorem fits : kept a ≤ a.height * 2^h := Nat.mul_le_mul_right _ a.fit

def outside (w : a.Physical → Index k → F) : Prop :=
  ∀ r, kept a ≤ r.val → ∀ c, w r c = 0

def signed (u : UInt8) : F :=
  if u.toNat < 128 then u.toNat else (u.toNat : F) - 256

theorem guarded (data : ByteArray)
    (ok : SuffixGuard.check data (a.height*2^h) (kept a) (2^k) = true) :
    outside (k := k) a (fun r c => signed data[r.val*2^k+c.val]!) := by
  intro r late c
  change signed data[r.val*2^k+c.val]! = 0
  rw [SuffixGuard.omitted ok r c late]
  simp [signed]

variable {a} {w : a.Physical → Index k → F}

theorem contraction (zero : outside a w) (α : a.Physical → E16) (c : Index k) :
    (∑ r : Fin (kept a), α (r.castLE (fits a)) * embed (w (r.castLE (fits a)) c)) =
    ∑ r : a.Physical, α r * embed (w r c) := by
  refine Fintype.sum_of_injective _ (Fin.castLE_injective (fits a)) _ _ ?_ (fun _ => rfl)
  intro r absent
  have late : kept a ≤ r.val := by
    by_contra! less
    exact absent ⟨⟨r.val,less⟩,rfl⟩
  rw [zero r late c, map_zero, mul_zero]

def selected (a : Shape h) (w : a.Physical → Index k → F) (j : ℕ) (r : Fin (kept a)) : F :=
  if valid : j < 2^Width 0 then
    coded (RingHom.id F) (Width 0) k (w (r.castLE (fits a))) ⟨j,valid⟩
  else 0

def fill (a : Shape h) (values : Fin (kept a) → F) (r : a.Physical) : F :=
  if live : r.val < kept a then values ⟨r.val,live⟩ else 0

theorem column (zero : outside a w) (j : ℕ) (r : a.Physical) :
    fill a (selected a w j) r =
      if valid : j < 2^Width 0 then
        coded (RingHom.id F) (Width 0) k (w r) ⟨j,valid⟩
      else 0 := by
  unfold fill
  split
  · rfl
  · next late =>
    have empty : w r = fun _ => 0 := funext (zero r (Nat.le_of_not_gt late))
    split
    · simp [coded,IndexedSteps.dot,empty]
    · rfl

variable {db : History} {inv pin : Digest} {x : Image} {files : Files} {i : Fin 336}
    {rows : List Reading}
    (b : Coordinates (table (sources x files i) rows))
    (reg : Enrolled db inv pin x)

abbrev shape := RegistryReplay.columns reg ((placed x files).shape i) b

def digits (r : (shape b reg).Physical) :=
  BaseColumns.row b.lo.length b.hi.length (sources x files i).width
    (matrix b) ((shape b reg).address r)

theorem padded (file : Manifest db x files) : outside (shape b reg) (digits b reg) := by
  intro r late c
  have omitted : (sources x files i).digits ≤ ((shape b reg).address r).1.val := by
    change (sources x files i).digits ≤ r.val / 2^b.hi.length
    exact (Nat.le_div_iff_mul_le (Nat.two_pow_pos _)).mpr late
  exact WeightBasis.outside b reg file _ _ _ _ (.inl omitted)

theorem gemv (file : Manifest db x files) (α : (shape b reg).Physical → E16)
    (c : Index ((sources x files i).width+b.lo.length)) :
    (∑ r : Fin (kept (shape b reg)), α (r.castLE (fits (shape b reg))) *
      embed (digits b reg (r.castLE (fits (shape b reg))) c)) =
    ∑ r : (shape b reg).Physical, α r * embed (digits b reg r c) :=
  contraction (padded b reg file) α c

def restored (j : ℕ) :=
  fill (shape b reg) (selected (shape b reg) (digits b reg) j)

theorem exactCells (file : Manifest db x files) :
    restored b reg = symbols b (shape b reg) := by
  funext j r
  exact column (padded b reg file) j r

theorem leaf (file : Manifest db x files) (src : ℕ) (salt : ℕ → Block) :
    message (shape b reg) src salt (restored b reg) =
    message (shape b reg) src salt (symbols b (shape b reg)) := by
  rw [exactCells b reg file]

theorem root (file : Manifest db x files) (hash : Hash) (src : ℕ) (salt : ℕ → Block) :
    build hash (Width 0) (message (shape b reg) src salt (restored b reg)) =
    registration hash src salt b (shape b reg) := by
  rw [leaf b reg file]
  rfl

def packed (data : ByteArray) (r : (shape b reg).Physical)
    (c : Index ((sources x files i).width + b.lo.length)) :=
  signed data[r.val * 2^((sources x files i).width + b.lo.length) + c.val]!

theorem checked (file : Manifest db x files) (data : ByteArray)
    (ok : SuffixGuard.check data ((shape b reg).height * 2^b.hi.length)
      (kept (shape b reg)) (2^((sources x files i).width + b.lo.length)) = true)
    (live : ∀ r : Fin (kept (shape b reg)),
      packed b reg data (r.castLE (fits (shape b reg))) =
      digits b reg (r.castLE (fits (shape b reg)))) :
    packed b reg data = digits b reg := by
  funext r
  by_cases small : r.val < kept (shape b reg)
  · exact live ⟨r.val,small⟩
  · have late := Nat.le_of_not_gt small
    have zero : outside (shape b reg) (packed b reg data) := guarded _ _ ok
    funext c
    rw [zero r late c,padded b reg file r late c]

end
end DigitSuffix
