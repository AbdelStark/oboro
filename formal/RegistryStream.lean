import PanelStream
import CellStream

/-! Indexed public BF16. Read the slot descriptor and tile root at
their byte offsets in the frozen OBLR image. The registry pin is
authenticated separately, as are all challenge answers. -/
namespace RegistryStream
open FieldStream (Block)
open BitWindow (little)
section
set_option maxHeartbeats 650000
set_option maxRecDepth 8192

def role (i : Fin 336) :=
  if i.val ≥ 320 then 224 else
    7*(i.val/10)+(if i.val%10 < 4 then i.val%10 else 4+(i.val%10-4)/2)

def prior (s : Nat) := 10*(s/7) + s%7 + (s%7-4)

def part (i : Fin 336) := i.val - prior (role i)

def base (s : Nat) := 16+2*64+65*4096*2+69*s+64*prior s

def rootAt (i : Fin 336) := base (role i)+69+64*part i

def total (s : Nat) :=
  if s = 224 then 128256
  else if s%7 = 1 ∨ s%7 = 2 then 1024
  else if s%7 = 4 ∨ s%7 = 5 then 14336
  else 4096

def stride (s : Nat) := if s%7 = 6 then 2048 else 8192

def offset (i : Fin 336) := stride (role i)*part i

def rows (i : Fin 336) := min (stride (role i)) (total (role i) - offset i)

def low (i : Fin 336) := 18-(if role i%7 = 6 then 14 else 12)

def rowBits (i : Fin 336) :=
  if rows i ≤ 1024 then 10 else if rows i ≤ 2048 then 11
  else if rows i ≤ 4096 then 12 else 13

def high (i : Fin 336) := rowBits i - low i

theorem roleBound (i : Fin 336) : role i < 225 := by
  unfold role
  split <;> try split
  all_goals omega

theorem offsetBound (i : Fin 336) : offset i < 2^32 := by
  unfold offset stride part
  split <;> omega

theorem region (i : Fin 336) :
    base (role i)+69 ≤ rootAt i ∧ rootAt i+64 ≤ 569653 := by
  have bound := roleBound i
  have pos : prior (role i) ≤ i.val := by
    unfold prior role
    split <;> try split
    all_goals omega
  unfold rootAt part base
  omega

def block (raw : ByteArray) (start : Nat) (room : start+64 ≤ raw.size) : Block :=
  ⟨raw.extract start (start+64),by rw [ByteArray.size_extract]; omega⟩

def tile (raw : ByteArray) (size : raw.size = 569653) (i : Fin 336)
    (registry norms : Block) (replies : Fin 5 → Block) (anchor : Block) : PanelStream.Tile :=
  have room := region i
  let addr := base (role i)
  ⟨registry,norms,List.ofFn replies,
    ⟨role i,by have := roleBound i; omega⟩,⟨offset i,offsetBound i⟩,
    block raw (rootAt i) (by omega),block raw addr (by unfold addr; omega),
    rows i,if role i % 7 = 6 then 14336 else 4096,low i,
    ⟨little raw (addr+64) 4,(BitWindow.little_reads (addr+64)
      (by unfold addr; omega : addr+64+4 ≤ raw.size)).fits⟩,
    little raw (addr+68) 1,16+4096*role i+16*part i,3+high i,anchor⟩

def occupied (n lo : Nat) := (n+2^lo-1)/2^lo

def columns (n lo hi digits : Nat) : CellStream.Shape :=
  ⟨hi,8,digits,occupied n lo⟩

theorem ceiling (n lo j : Nat) :
    occupied n lo ≤ j ↔ n ≤ j * 2^lo := by
  have pos : 0 < 2^lo := Nat.two_pow_pos _
  rw [occupied,Nat.div_le_iff_le_mul pos]
  omega

theorem fits {n lo hi : Nat} (room : n ≤ 2^(lo+hi)) :
    occupied n lo ≤ 2^hi := by
  rw [ceiling,Nat.mul_comm,← Nat.pow_add]
  exact room

theorem live (n lo j : Nat) : j < occupied n lo ↔ j * 2^lo < n := by
  simpa only [Nat.not_le] using not_congr (ceiling n lo j)

end
end RegistryStream
