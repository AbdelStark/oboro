import RegistryStream
import PanelMessages
import ModelImage
import CellReplay
import CausalEvaluation

/-! Addressing and compact geometry are derived from the same enrolled
image and source placement as the rest of the public session. -/
namespace RegistryReplay
open BitWindow (bit little)
open FieldStream (Block)
open ChallengeFrames (digest)
open WireOctets (view)
open ModelImage (Image Shape Enrolled)
open JointInputs (History)
open HashDependencies (Digest)
open TileMap (locate)
open FrozenDecoder (Source Reading table)
open CausalEvaluation (Coordinates)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

def image (raw : ByteArray) (_size : raw.size = 569653) : Image :=
  fun i => bit raw i.val

variable {raw : ByteArray} (size : raw.size = 569653)
include size

theorem bits : List.ofFn (image raw size) = view raw := by
  apply List.ext_getElem
  · rw [List.length_ofFn,WireOctets.size,size]
  · intro j _ _
    rw [List.getElem_ofFn,WireOctets.get]
    rfl

theorem block (addr : ℕ) (fits : addr+64 ≤ raw.size) :
    digest (RegistryStream.block raw addr fits) =
    ModelImage.read (image raw size) addr 512 (by omega) := by
  funext i
  have within : i.val/8 < (raw.extract addr (addr+64)).size := by
    rw [ByteArray.size_extract]
    omega
  change bit (raw.extract addr (addr+64)) i.val = bit raw (8*addr+i.val)
  rw [bit,bit,show (8*addr+i.val)/8 = addr+i.val/8 by omega,
    show (8*addr+i.val)%8 = i.val%8 by omega]
  rw [Array.getElem?_eq_getElem (by exact within),Array.getElem?_eq_getElem
    (by change addr+i.val/8 < raw.size; omega)]
  simp only [Option.getD_some,← ByteArray.getElem_eq_getElem_data,ByteArray.getElem_extract]

theorem number (addr n : ℕ) (fits : addr+n ≤ raw.size) :
    little raw addr n =
    (ModelImage.number (image raw size) addr (8*n) (by omega)).val := by
  let a : OracleAddress.Address := ⟨view raw,by rw [WireOctets.size,size]; decide⟩
  rw [← WireOctets.little_le (a := a) rfl fits,FrozenDecoder.le]
  have h : a.val = List.ofFn (image raw size) := (bits size).symm
  rw [h,ModelImage.field addr _ (by omega)]
  rfl

theorem matched (i : Fin 336) (m pin : Block) (r : Fin 5 → Block) (answer : Block) :
    let d := RegistryStream.tile raw size i m pin r answer
    PanelMessages.anchor d = ModelImage.anchors (image raw size) i ∧
    d.slot = ModelImage.slot (locate i) ∧ d.offset = ModelImage.atRow (locate i) ∧
    d.replies.map digest = List.ofFn (fun j => digest (r j)) := by
  intro d
  refine ⟨?_,rfl,rfl,List.map_ofFn⟩
  have room := RegistryStream.region i
  have ex : (RegistryStream.tile raw size i m pin r answer).exponent =
      ModelImage.exponent (image raw size) (locate i).role := by
    apply Fin.ext
    exact number size (RegistryStream.base (RegistryStream.role i)+64) 4 (by omega)
  unfold PanelMessages.anchor ModelImage.anchors ModelImage.anchor
  dsimp only [d]
  rw [ex]
  unfold RegistryStream.tile
  dsimp only
  rw [block size,block size]
  rfl

theorem same {i : Fin 336} {s : Source}
    (placed : Shape (image raw size) (locate i) s)
    (m pin : Block) (r : Fin 5 → Block) (answer : Block) :
    PanelMessages.same (RegistryStream.tile raw size i m pin r answer) s := by
  refine ⟨placed.height,placed.inner,placed.bottom,placed.planes.trans ?_⟩
  have room := RegistryStream.region i
  exact (number size (RegistryStream.base (RegistryStream.role i)+68) 1 (by omega)).symm

omit size
variable {x : Image} {i : Fin 336} {s : Source} {rs : List Reading}
    {db : History} {inv m : Digest} (reg : Enrolled db inv m x)
    (placed : Shape x (locate i) s) (b : Coordinates (table s rs))

theorem lengths : b.lo.length = s.low ∧ b.hi.length = s.high := by
  constructor
  · have h : b.lo.length = (JointPrefix.zeros s.low).length := b.low
    simpa only [JointPrefix.zeros,List.length_replicate] using h
  · have h : b.hi.length = (JointPrefix.zeros s.high).length := b.high
    simpa only [JointPrefix.zeros,List.length_replicate] using h

include placed
theorem room : s.rows ≤ 2^(b.lo++b.hi).length := by
  rw [List.length_append,(lengths b).1,(lengths b).2,placed.bottom,placed.top,
    (TileMap.dyadic (locate i)).2.2.2.1,placed.height]
  exact (TileMap.dyadic _).2.1

theorem upper : s.rows ≤ 8192 := by
  rw [placed.height]
  apply le_trans (TileMap.extent (locate i)).2.1
  unfold TileMap.stride
  split <;> decide

include reg
def columns (reg : Enrolled db inv m x) (placed : Shape x (locate i) s)
    (b : Coordinates (table s rs)) : BaseColumns.Shape b.hi.length :=
  ⟨s.digits,8,RegistryStream.occupied s.rows b.lo.length,
    (ModelImage.dimensions reg placed).2.2.2.1,le_rfl,by
      apply RegistryStream.fits
      rw [← List.length_append]
      exact room placed b⟩

theorem restored :
    CellReplay.layout (columns reg placed b) =
    RegistryStream.columns (RegistryStream.rows i) (RegistryStream.low i)
      (RegistryStream.high i) (ModelImage.digits x (locate i).role) := by
  simp only [columns,CellReplay.layout,RegistryStream.columns,
    (lengths b).1,(lengths b).2,placed.height,placed.planes,placed.bottom,placed.top]
  rfl

theorem physical :
    (CellReplay.layout (columns reg placed b)).rows = 2^(ModelImage.anchors x i).first := by
  change 8 * 2^b.hi.length = 2^(ModelImage.anchor x (locate i)).first
  rw [(lengths b).2,(ModelImage.dimensions reg placed).2.2.2.2.2.2.2.2.1,Nat.pow_add]

end
end RegistryReplay
