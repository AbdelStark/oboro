import FrozenRelease

/-! Binding of public model, request, slot and grid fields in the
joint SHA-512 operands. Byte offsets are zero-based. -/
namespace JointFields
open JointInputs OracleAddress HashDependencies TranscriptHistory
open ReachableColumns (get get_at)
open FrozenDecoder (Reading Source le)
open ExpansionMasks (octets byte)
open CanonicalPanels (Recorded Anchor)
noncomputable section

set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {x : Address} {c : Context} {db : History}

theorem number {n v : ℕ} (limit : v < 2^n) :
    (BitVec.ofBoolListLE (List.ofFn fun j : Fin n => v.testBit j.val)).toNat = v := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [BitVec.testBit_toNat, BitVec.getLsbD_ofBoolListLE,List.getD_eq_getElem?_getD]
  by_cases small : i < n
  · rw [List.getElem?_eq_getElem (by simpa only [List.length_ofFn]),List.getElem_ofFn]
    rfl
  · have hi : 2^n ≤ 2^i := Nat.pow_le_pow_right (by decide) (by omega)
    rw [List.getElem?_eq_none (by rw [List.length_ofFn]; omega),
      Nat.testBit_lt_two_pow (lt_of_lt_of_le limit hi)]
    rfl

theorem word {start v : ℕ} (p tail : List Bool) (fit : v < 2^32)
    (wire : x.val = p ++ u32 v ++ tail) (pre : p.length = 8*start) :
    le x start 4 = v := by
  rw [FrozenDecoder.readAt x p (u32 v) tail wire pre (by simp [u32])]
  exact number fit

def tag := octets ("OBORO-OBPR2-context".toList.map Char.toNat)
private theorem tagSize : tag.length = 8*19 := by decide +kernel

theorem header (h : x.val = body c) :
    get x.val 19 = c.registry ∧ get x.val 91 = c.request ∧
    le x 155 4 = c.slot.val ∧ le x 159 4 = c.offset.val ∧
    get x.val 163 = c.anchor := by
  let a := tag ++ List.ofFn c.registry ++ u64 0
  let b := a ++ List.ofFn c.request
  let t := List.ofFn c.anchor ++ (u32 c.rows.length ++ fields 0 c.rows)
  have size : a.length = 8*91 := by
    simp only [a,List.length_append,tagSize,u64,List.length_ofFn]
  have wide : b.length = 8*155 := by simp only [b,List.length_append,size,List.length_ofFn]
  have bytes : x.val = b ++ u32 c.slot.val ++ u32 c.offset.val ++ t := h
  refine ⟨?_,?_,?_,?_,by rw [h,descriptor]⟩
  · rw [bytes]
    simpa only [b,a,List.append_assoc] using get_at 19 tag
      (u64 0 ++ (List.ofFn c.request ++ (u32 c.slot.val ++ (u32 c.offset.val ++ t)))) tagSize c.registry
  · rw [bytes]
    simpa only [b,List.append_assoc] using get_at 91 a
      (u32 c.slot.val ++ (u32 c.offset.val ++ t)) size c.request
  · exact word b (u32 c.offset.val ++ t) c.slot.isLt (by rw [← List.append_assoc]; exact bytes) wide
  · exact word (b ++ u32 c.slot.val) t c.offset.isLt bytes
      (by simp only [List.length_append,wide,u32,List.length_ofFn])

theorem located (rows : List Grid) (index : Fin rows.length) (start : ℕ) :
    ∃ p tail, p.length = 8*73*index.val ∧
      fields start rows = p ++ (u32 (start+index.val) ++
        (u32 (rows.get index).exponent.val ++ (byte (rows.get index).digits.val ++
          (List.ofFn (rows.get index).input ++ tail)))) := by
  induction rows generalizing start with
  | nil => exact Fin.elim0 index
  | cons g rows ih =>
    cases index using Fin.cases with
    | zero => exact ⟨[],fields (start+1) rows,rfl,rfl⟩
    | succ i =>
      obtain ⟨p,tail,size,eq⟩ := ih i (start+1)
      refine ⟨u32 start ++ u32 g.exponent.val ++ byte g.digits.val ++ List.ofFn g.input ++ p,
        tail,?_,?_⟩
      · simp only [List.length_append,size,u32,byte,List.length_ofFn,Fin.val_succ]
        omega
      · simp only [fields,eq,List.append_assoc,List.get_eq_getElem,Fin.val_succ,List.getElem_cons_succ]
        rw [show start+1+i.val = start+(i.val+1) by omega]

theorem grid (h : x.val = body c) (small : c.rows.length ≤ 32) (i : Fin c.rows.length) :
    le x 227 4 = c.rows.length ∧
    le x (231+73*i.val) 4 = i.val ∧
    le x (235+73*i.val) 4 = (c.rows.get i).exponent.val ∧
    le x (239+73*i.val) 1 = (c.rows.get i).digits.val ∧
    get x.val (240+73*i.val) = (c.rows.get i).input := by
  obtain ⟨p,t,size,eq⟩ := located c.rows i 0
  rw [Nat.zero_add] at eq
  let a := head c ++ List.ofFn c.anchor
  let b := a ++ u32 c.rows.length ++ p
  let g := c.rows.get i
  let tail := List.ofFn g.input ++ t
  have sa : a.length = 8*227 := by simp only [a,List.length_append,JointInputs.header,List.length_ofFn]
  have sb : b.length = 8*(231+73*i.val) := by
    simp only [b,List.length_append,sa,u32,size,List.length_ofFn]; omega
  have wire : x.val = b ++ u32 i.val ++ u32 g.exponent.val ++ byte g.digits.val ++ tail := by
    rw [h,body,eq]
    simp only [b,a,tail,g,List.append_assoc]
  refine ⟨word a (fields 0 c.rows) (by omega) ?_ sa,?_,?_,?_,by rw [h,row]⟩
  · rw [h,body]; simp only [a,List.append_assoc]
  · apply word b (u32 g.exponent.val ++ byte g.digits.val ++ tail) (by omega) _ sb
    simp only [wire,List.append_assoc]
  · apply word (b ++ u32 i.val) (byte g.digits.val ++ tail) g.exponent.isLt
    · simp only [wire,List.append_assoc]
    · simp only [List.length_append,sb,u32,List.length_ofFn]; omega
  · rw [FrozenDecoder.readAt x (b ++ u32 i.val ++ u32 g.exponent.val) (byte g.digits.val)
      tail wire (by simp only [List.length_append,sb,u32,List.length_ofFn]; omega)
      (by simp [byte])]
    exact number (n := 8) g.digits.isLt

variable {s : Source} {a : Anchor} {r : Request} {b : Bytes}

theorem decoded (p : Recorded s a db r b) (small : r.count ≤ 32)
    (i : Fin r.count) (claim : PackingWire.Position) :
    ∃ (addr : Address) (g : Grid), b.rows[i.val]? = some addr ∧
      p.context.rows[i.val]? = some g ∧ (addr,g.input) ∈ db ∧
      FrozenDecoder.read b i.val claim =
        some ⟨addr,(g.exponent.val+133)%2^32,g.digits.val,claim⟩ := by
  have j : i.val < p.context.rows.length := p.count ▸ i.isLt
  have k : i.val < b.rows.length := p.inputs.length_eq.symm ▸ j
  obtain ⟨_,_,u,v,_⟩ := grid p.linked (p.count ▸ small) ⟨_,j⟩
  refine ⟨_,_,List.getElem?_eq_getElem k,List.getElem?_eq_getElem j,p.inputs.get k j,?_⟩
  simp only [FrozenDecoder.read,List.getElem?_eq_getElem k,u,v,List.get_eq_getElem]
  rfl

private theorem descriptors {g h : Grid}
    (exp : g.exponent.val = h.exponent.val) (digit : g.digits.val = h.digits.val)
    (input : g.input = h.input) : g = h := by
  cases g; cases h
  congr <;> first | exact Fin.ext exp | exact Fin.ext digit

theorem same {d : Context} (left : x.val = body c) (right : x.val = body d)
    (small : c.rows.length ≤ 32) : c = d := by
  obtain ⟨reg,req,slot,offset,anchor⟩ := header left
  obtain ⟨reg',req',slot',offset',anchor'⟩ := header right
  have count : c.rows.length = d.rows.length := by
    have e := congrArg List.length (left.symm.trans right)
    rw [size,size] at e
    omega
  have rows : c.rows = d.rows := by
    refine List.ext_getElem count ?_
    intro i a b
    obtain ⟨_,_,u,v,w⟩ := grid left small ⟨i,a⟩
    obtain ⟨_,_,u',v',w'⟩ := grid right (count ▸ small) ⟨i,b⟩
    exact descriptors (u.symm.trans u') (v.symm.trans v') (w.symm.trans w')
  cases c; cases d
  congr
  · exact reg.symm.trans reg'
  · exact req.symm.trans req'
  · exact Fin.ext (slot.symm.trans slot')
  · exact Fin.ext (offset.symm.trans offset')
  · exact anchor.symm.trans anchor'

private theorem fixed {v : Digest} {x y : Address}
    (safe : ¬ AuthenticatedGraph.Alias db)
    (left : (x,v) ∈ db) (right : (y,v) ∈ db) : x = y :=
  Classical.byContradiction fun ne => safe ⟨_,_,_,left,right,ne⟩

/-- Two uses of one joint context and claim message under the same
raw log agree even when the enrollment or claimed words are disputed. -/
theorem immutable {s' : Source} {a' : Anchor} {b' : Bytes}
    (safe : ¬ AuthenticatedGraph.Alias db)
    (p : Recorded s a db r b) (q : Recorded s' a' db r b') (small : r.count ≤ 32) :
    p.context = q.context ∧ b.context = b'.context ∧ b.frame = b'.frame ∧
    b.anchor = b'.anchor ∧ b.rows = b'.rows := by
  have l := canonical p.context p.first p.second p.linked p.count
    p.header p.frame p.anchor p.inputs
  have h := canonical q.context q.first q.second q.linked q.count
    q.header q.frame q.anchor q.inputs
  have ctx := fixed safe l.context h.context
  refine ⟨same p.linked ((congrArg Subtype.val ctx).trans q.linked) (p.count ▸ small),
    ctx, fixed safe l.frame h.frame, fixed safe l.anchor ?_, ?_⟩
  · rw [ctx]; exact h.anchor
  · refine List.ext_getElem (l.size.trans h.size.symm) ?_
    intro i il ir
    have ln := l.inputs ⟨i,il⟩
    rw [ctx] at ln
    exact fixed safe ln (h.inputs ⟨i,ir⟩)

theorem epoch (h : x.val = body c) : le x 83 8 = 0 := by
  let tail := List.ofFn c.request ++ u32 c.slot.val ++ u32 c.offset.val ++
    List.ofFn c.anchor ++ u32 c.rows.length ++ fields 0 c.rows
  rw [FrozenDecoder.readAt x (tag ++ List.ofFn c.registry) (u64 0) tail
    (by rw [h]; simp only [body,head,tail,tag,List.append_assoc])
    (by simp only [List.length_append,tagSize,List.length_ofFn])
    (by simp only [u64,List.length_ofFn])]
  exact number (n := 64) (by decide)

def rowBits (xs : List Bf16Grid.Word) :=
  (xs.map fun v => List.ofFn fun i : Fin 16 => v.val.testBit i.val).flatten

theorem rowSize (xs : List Bf16Grid.Word) : (rowBits xs).length = 16*xs.length := by
  induction xs with
  | nil => rfl
  | cons h t ih =>
    simp only [rowBits,List.map_cons,List.flatten_cons,List.length_append,
      List.length_ofFn,List.length_cons] at *
    omega

/-- Each input element used at the edge is the little-endian word
at that position in the hashed public row. -/
theorem input {z : Reading} (xs : List Bf16Grid.Word)
    (bytes : z.input.val = rowBits xs) (i : Fin xs.length) :
    FrozenDecoder.word z i.val = xs.get i := by
  have split : z.input.val = rowBits (xs.take i.val) ++
      List.ofFn (fun j : Fin 16 => (xs.get i).val.testBit j.val) ++ rowBits (xs.drop (i.val+1)) := by
    have parts : xs = xs.take i.val ++ xs.get i :: xs.drop (i.val+1) := by
      conv => lhs; rw [← List.take_append_drop i.val xs]
      rw [List.drop_eq_getElem_cons i.isLt,List.get_eq_getElem]
    rw [bytes]
    conv => lhs; rw [parts]
    simp only [rowBits,List.map_append,List.map_cons,List.flatten_append,List.flatten_cons,List.append_assoc]
  apply Fin.ext
  have at_i := FrozenDecoder.readAt z.input (start := 2*i.val) (width := 2)
    _ _ _ split (by rw [rowSize,List.length_take,Nat.min_eq_left i.isLt.le]; omega)
    (by simp only [List.length_ofFn])
  change le z.input (2*i.val) 2 % 65536 = (xs.get i).val
  rw [at_i,number (n := 16) (xs.get i).isLt,Nat.mod_eq_of_lt (xs.get i).isLt]

end
end JointFields
