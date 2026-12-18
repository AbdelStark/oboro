import FieldStream
import FrozenDecoder

/-! Reading byte arrays as oracle inputs and recovering little-endian words. -/
namespace WireOctets
open BitWindow
open FieldStream (put put_size)
open OracleAddress (Address)
open FrozenDecoder (bytes le)
open TranscriptHistory (Valid)
noncomputable section
set_option maxHeartbeats 550000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

def view (b : ByteArray) :=
  List.ofFn fun i : Fin (8*b.size) => bit b i.val

theorem size (b : ByteArray) : (view b).length = 8*b.size := List.length_ofFn

theorem valid (b : ByteArray) (h : b.size < 2^64) : Valid (view b) := by
  rw [Valid,size]
  omega

theorem get {b : ByteArray} {i : ℕ} (h : i < (view b).length) :
    (view b)[i] = bit b i := List.getElem_ofFn h

theorem append (a b : ByteArray) : view (a ++ b) = view a ++ view b := by
  refine List.ext_getElem (by rw [size,List.length_append,size,size,ByteArray.size_append,
    Nat.left_distrib]) ?_
  intro i hi _
  rw [get]
  by_cases h : i < (view a).length
  · rw [List.getElem_append_left h,get,bit,ByteArray.data_append,
      Array.getElem?_append_left (by rw [size] at h; change i/8 < a.size; omega)]
    rfl
  · rw [List.getElem_append_right (by omega),get,bit,bit,ByteArray.data_append]
    rw [size] at h ⊢
    rw [Array.getElem?_append_right (by change a.size ≤ i/8; omega)]
    rw [show (i-8*a.size)/8 = i/8-a.data.size by change _ = _-a.size; omega,
      show (i-8*a.size)%8 = i%8 by omega]

theorem faithful : Function.Injective view := by
  intro a b eq
  have n : a.size = b.size := by
    have e := congrArg List.length eq
    rw [size,size] at e
    omega
  apply ByteArray.ext
  refine Array.ext n (fun i hi hj => UInt8.toNat_inj.mp ?_)
  have ha := byte (b := a) hi
  have hb := byte (b := b) hj
  apply unique ha
  refine ⟨ha.room,hb.fits,?_⟩
  intro j hj'
  have k : 8*i+j < (view a).length := by
    rw [size]; change i < a.size at hi; omega
  have l : 8*i+j < (view b).length := by rw [← eq]; exact k
  refine (hb.atBit j hj').trans ?_
  rw [← get k,← get l]
  simp only [eq]

theorem stored (n x : ℕ) :
    view (put n x) = List.ofFn (fun j : Fin (8*n) => x.testBit j.val) := by
  refine List.ext_getElem (by rw [size,put_size,List.length_ofFn]) ?_
  intro i hi _
  rw [get,List.getElem_ofFn,bit]
  rw [size,put_size] at hi
  have room : i/8 < n := by omega
  have atByte : (put n x).data[i/8]? = some (x >>> (8*(i/8))).toUInt8 := by
    simp [put,room]
  rw [atByte]
  change ((x >>> (8*(i/8))) % 2^8).testBit (i%8) = x.testBit i
  rw [Nat.testBit_mod_two_pow,decide_eq_true (by omega : i%8 < 8),Bool.true_and,
    Nat.testBit_shiftRight,show 8*(i/8)+i%8 = i by omega]

theorem sliceBits {b : ByteArray} {start n : ℕ} (room : start+n ≤ b.size) :
    ((view b).drop (8*start)).take (8*n) =
      List.ofFn (fun j : Fin (8*n) => (little b start n).testBit j.val) := by
  refine List.ext_getElem (by rw [List.length_take,List.length_drop,size,List.length_ofFn]; omega) ?_
  intro i _ h
  rw [List.length_ofFn] at h
  rw [List.getElem_take,List.getElem_drop,get,List.getElem_ofFn]
  exact ((little_reads start room).atBit i h).symm

theorem read_after {a b c : ByteArray} (n x : ℕ) (fits : x < 2^(8*n))
    (h : b = a ++ put n x ++ c) : little b a.size n = x := by
  subst b
  refine unique (little_reads _ (by rw [ByteArray.size_append,ByteArray.size_append,put_size]; omega)) ?_
  refine ⟨by rw [ByteArray.size_append,ByteArray.size_append,put_size]; omega,fits,?_⟩
  intro i hi
  have inside : 8*a.size+i < (view (a ++ put n x ++ c)).length := by
    rw [size,ByteArray.size_append,ByteArray.size_append,put_size]
    omega
  rw [← get inside]
  simp only [append,stored,List.getElem_append_left (by
    rw [List.length_append,size,List.length_ofFn]; omega :
    8*a.size+i < (view a ++ List.ofFn (fun j : Fin (8*n) => x.testBit j.val)).length)]
  rw [List.getElem_append_right (by rw [size];omega),List.getElem_ofFn]
  congr 1
  dsimp
  rw [size]
  omega

theorem little_le {a : Address} {b : ByteArray} (eq : a.val = view b)
    {start n : ℕ} (room : start+n ≤ b.size) : le a start n = little b start n := by
  have fits := (little_reads start room).fits
  rw [le,eq,sliceBits room]
  apply Nat.eq_of_testBit_eq
  intro i
  rw [BitVec.testBit_toNat,BitVec.getLsbD_ofBoolListLE,List.getD_eq_getElem?_getD]
  by_cases small : i < 8*n
  · rw [List.getElem?_eq_getElem (by rw [List.length_ofFn];exact small),List.getElem_ofFn]
    rfl
  · have hi : 2^(8*n) ≤ 2^i := Nat.pow_le_pow_right (by decide) (by omega)
    rw [List.getElem?_eq_none (by rw [List.length_ofFn];omega),
      Nat.testBit_lt_two_pow (lt_of_lt_of_le fits hi)]
    rfl

theorem decode {a : Address} (aligned : Valid a.val) : view (bytes a) = a.val := by
  have count : (bytes a).size = a.val.length/8 := by simp [ByteArray.size,bytes]
  refine List.ext_getElem (by rw [size,count,← aligned.1]) ?_
  intro i _ hi
  have room : i/8 < a.val.length/8 := by have := aligned.1; omega
  rw [get,bit,FrozenDecoder.byteAt a ⟨i/8,room⟩]
  change ((le a (i/8) 1) % 2^8).testBit (i%8) = a.val[i]
  rw [Nat.testBit_mod_two_pow,decide_eq_true (by omega : i%8 < 8),Bool.true_and,le,
    BitVec.testBit_toNat,BitVec.getLsbD_ofBoolListLE,List.getD_eq_getElem?_getD]
  rw [List.getElem?_eq_getElem (by rw [List.length_take,List.length_drop]; omega)]
  simp only [Option.getD_some,List.getElem_take,List.getElem_drop]
  congr 1
  omega

theorem recover {a : Address} {b : ByteArray} (eq : a.val = view b) (h : b.size < 2^64) :
    bytes a = b := by
  apply faithful
  exact (decode (eq ▸ valid b h)).trans eq

theorem word {a : Address} {start n : ℕ} (h : Valid a.val)
    (room : start+n ≤ (bytes a).size) :
    little (bytes a) start n = le a start n := (little_le (decode h).symm room).symm

end
end WireOctets
