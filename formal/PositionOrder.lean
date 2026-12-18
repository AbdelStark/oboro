import RequestBindings

/-! Local-to-global order of the checked OBIC readings. -/
namespace PositionOrder
open JointInputs JointPrefix OracleAddress HashDependencies
open CanonicalPanels (Recorded Anchor)
open FrozenDecoder (Source Reading cohort ordinal table fromBytes)
open RequestBindings (Bound)
open Bf16Grid (Word Represents)
open PlaneBounds (Covers Norm planes)
open RowBindings (Index)
noncomputable section

set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {past tape db : History} {last : Digest} {rs : List Request} {s : Source}
  {a : Anchor} {bs : List Bytes} {groups : List (List Reading)}

def width (g : Fin 32) := if g.val = 31 then 31 else 32
def panel (b : Fin 5) (g : Fin 32) := 32*b.val + g.val
def first (b : Fin 5) (g : Fin 32) := 1023*b.val + 32*g.val

/-- All 160 offsets refer to the parsed prefix, including the
31-position tail of each request. -/
theorem order : ∀ (b : Fin 5) (g : Fin 32),
    (sizes schedule)[panel b g]? = some (width g) ∧
    ((sizes schedule).take (panel b g)).sum = first b g := by
  decide +kernel

theorem extent (b : Fin 5) (g : Fin 32) (i : Fin (width g)) :
    32*g.val+i.val < 1023 ∧ first b g+i.val < 5115 := by
  have := i.isLt
  unfold first
  unfold width at this
  split at this <;> omega

def position (b : Fin 5) (g : Fin 32) (i : Fin (width g)) : Option (Fin 5114) :=
  if first b g+i.val = 0 then none
  else some ⟨first b g+i.val-1, by have := extent b g i; omega⟩

theorem index (b : Fin 5) (g : Fin 32) (i : Fin (width g)) :
    ordinal (position b g i) = first b g+i.val := by
  unfold position
  split <;> simp only [ordinal,Option.map_none,Option.map_some,Option.getD_none,Option.getD_some] <;> omega

theorem unique {b b' : Fin 5} {g g' : Fin 32} {i : Fin (width g)} {j : Fin (width g')}
    (h : position b g i = position b' g' j) : b = b' ∧ g = g' ∧ i.val = j.val := by
  have eq := congrArg ordinal h
  rw [index,index] at eq
  have lo := extent b g i
  have hi := extent b' g' j
  have a : i.val < 32 := by have := i.isLt; unfold width at this; split at this <;> omega
  have c : j.val < 32 := by have := j.isLt; unfold width at this; split at this <;> omega
  unfold first at eq
  have hb : b.val = b'.val := by omega
  have hg : g.val = g'.val := by omega
  exact ⟨Fin.ext hb,Fin.ext hg,by omega⟩

/-- Every live assignment has a cohort and a local row. -/
theorem covers (p : Option (Fin 5114)) :
    ∃ (b : Fin 5) (g : Fin 32) (i : Fin (width g)), position b g i = p := by
  let x := ordinal p
  have n : x < 5115 := FrozenDecoder.extent p
  let b : Fin 5 := ⟨x/1023,by omega⟩
  let g : Fin 32 := ⟨(x%1023)/32,by omega⟩
  let i : Fin (width g) := ⟨(x%1023)%32,by
    simp only [width,g]
    split <;> omega⟩
  refine ⟨b,g,i,FrozenDecoder.slot.injective (Fin.ext ?_)⟩
  change ordinal (position b g i) = x
  rw [index]
  simp only [first,b,g,i]
  omega

private theorem counts
    (start : check past = some (rs,last))
    (seen : List.Forall₂ (fun r b => Nonempty (Recorded s a tape r b)) rs bs)
    (read : List.Forall₂ (fun b ys => cohort s b = some ys) bs groups) :
    groups.map List.length = sizes schedule := by
  rw [← CanonicalPanels.layout start]
  clear start
  induction seen generalizing groups with
  | nil => cases read; rfl
  | cons h _ ih =>
    cases read with
    | cons dec next =>
      obtain ⟨item⟩ := h
      rw [List.map_cons,List.map_cons,ih next,(FrozenDecoder.panel dec).2.1,
        item.inputs.length_eq,← item.count]

private theorem atFlat (b : Fin 5) (g : Fin 32) (i : Fin (width g))
    (ns : groups.map List.length = sizes schedule)
    (inBounds : panel b g < groups.length)
    (atRow : i.val < groups[panel b g].length) :
    groups.flatten[ordinal (position b g i)]? = some groups[panel b g][i.val] := by
  have size : (groups.take (panel b g)).flatten.length = first b g := by
    rw [List.length_flatten,List.map_take,ns,(order b g).2]
  rw [index]
  conv => lhs; rw [← List.take_append_drop (panel b g) groups]
  rw [List.drop_eq_getElem_cons inBounds,List.flatten_append,List.flatten_cons,
    List.getElem?_append_right (by omega),size,Nat.add_sub_cancel_left,
    List.getElem?_append_left atRow,List.getElem?_eq_getElem atRow]

/-- The selected word, descriptor and claim come from the same
entry of the selected context and frame. -/
structure Located (s : Source) (a : Anchor) (tape : History)
    (rs : List Request) (bs : List Bytes) (groups : List (List Reading))
    (b : Fin 5) (g : Fin 32) (i : Fin (width g)) where
  request : Request
  packet : Bytes
  rows : List Reading
  item : Recorded s a tape request packet
  req : rs[panel b g]? = some request
  pkt : bs[panel b g]? = some packet
  block : groups[panel b g]? = some rows
  count : request.count = width g
  decode : cohort s packet = some rows
  frame : Array PackingWire.Position
  wire : PackingWire.frame s.rows packet.rows.length (FrozenDecoder.bytes packet.frame) = some frame
  desc : Grid
  reading : Reading
  atInput : packet.rows[i.val]? = some reading.input
  atGrid : item.context.rows[i.val]? = some desc
  atFrame : frame[i.val]? = some reading.packed
  atLocal : rows[i.val]? = some reading
  atGlobal : groups.flatten[ordinal (position b g i)]? = some reading
  recorded : (reading.input,desc.input) ∈ tape
  grid : reading.grid = (desc.exponent.val+133)%2^32
  digits : reading.digits = desc.digits.val
  ready : FrozenDecoder.ready s reading

theorem locate
    (start : check past = some (rs,last))
    (seen : List.Forall₂ (fun r b => Nonempty (Recorded s a tape r b)) rs bs)
    (read : List.Forall₂ (fun b ys => cohort s b = some ys) bs groups)
    (b : Fin 5) (g : Fin 32) (i : Fin (width g)) :
    Nonempty (Located s a tape rs bs groups b g i) := by
  have shape := (order b g).1
  rw [← CanonicalPanels.layout start,List.getElem?_map] at shape
  have hb : panel b g < rs.length := by
    by_contra! h
    rw [List.getElem?_eq_none h] at shape
    cases shape
  rw [List.getElem?_eq_getElem hb,Option.map_some,Option.some.injEq] at shape
  have hp := hb
  rw [seen.length_eq] at hp
  have hl := hp
  rw [read.length_eq] at hl
  obtain ⟨entry⟩ := seen.get hb hp
  change Recorded s a tape rs[panel b g] bs[panel b g] at entry
  have h : cohort s bs[panel b g] = some groups[panel b g] := read.get hp hl
  obtain ⟨ok,len,ps,wire,pairs⟩ := FrozenDecoder.panel h
  have live : i.val < rs[panel b g].count := shape.symm ▸ i.isLt
  have inputs : i.val < bs[panel b g].rows.length := by
    rw [entry.inputs.length_eq,← entry.count]; exact live
  have inside : i.val < groups[panel b g].length := by rw [len]; exact inputs
  have hit := pairs.get (i := i.val) (by rwa [List.length_range]) inside
  simp only [List.get_eq_getElem,List.getElem_range] at hit
  obtain ⟨claim,packed,got⟩ := hit
  obtain ⟨addr,d,inp,des,auth,fields⟩ := JointFields.decoded entry
    (CanonicalPanels.lengths start _ (List.getElem_mem hb)).2 ⟨i.val,live⟩ claim
  have row : groups[panel b g][i.val] = ⟨addr,(d.exponent.val+133)%2^32,d.digits.val,claim⟩ :=
    Option.some.inj (got.symm.trans fields)
  refine ⟨⟨_,_,_,entry,List.getElem?_eq_getElem hb,List.getElem?_eq_getElem hp,
    List.getElem?_eq_getElem hl,shape,h,ps,wire,d,groups[panel b g][i.val],
    ?_,des,?_,List.getElem?_eq_getElem inside,
    atFlat b g i (counts start seen read) hl inside,?_,?_,?_,ok _ (List.getElem_mem inside)⟩⟩
  all_goals rw [row]
  · exact inp
  · exact packed
  · exact auth

variable {b : Fin 5} {g : Fin 32} {i : Fin (width g)}

theorem stable {xs : List Bytes} {ys : List (List Reading)} {other : Anchor}
    (clean : ¬ AuthenticatedGraph.Alias tape)
    (x : Located s a tape rs bs groups b g i)
    (y : Located s other tape rs xs ys b g i) :
    x.item.context = y.item.context ∧ x.packet = y.packet ∧ x.reading = y.reading := by
  have req := Option.some.inj (x.req.symm.trans y.req)
  have size : x.request.count ≤ 32 := by rw [x.count]; unfold width; split <;> decide
  have oc : x.item.context = y.item.context ∧ x.packet.context = y.packet.context ∧
      x.packet.frame = y.packet.frame ∧ x.packet.anchor = y.packet.anchor ∧
      x.packet.rows = y.packet.rows := by
    have aux {r t : Request} {l m : Bytes} (eq : r = t)
        (k : r.count ≤ 32) (z : Recorded s a tape r l) (v : Recorded s other tape t m) :
        z.context = v.context ∧ l.context = m.context ∧ l.frame = m.frame ∧
          l.anchor = m.anchor ∧ l.rows = m.rows := by
      subst t
      exact JointFields.immutable clean z v k
    exact aux req size x.item y.item
  obtain ⟨ctx,c,f,d,t⟩ := oc
  have same : x.packet = y.packet := by
    cases ex : x.packet
    cases ey : y.packet
    rw [ex,ey] at c f d t
    congr 1
  have h := x.decode
  rw [same,y.decode] at h
  have p := y.atLocal
  rw [Option.some.inj h,x.atLocal] at p
  exact ⟨ctx,same,Option.some.inj p⟩

def padded (s : Source) (xs : List Word) (j : Index s.width) : Word :=
  xs[j.val]?.getD 0

theorem words (x : Located s a tape rs bs groups b g i)
    (xs : List Word) (raw : x.reading.input.val = JointFields.rowBits xs) :
    xs.length = s.k ∧ FrozenDecoder.vector s x.reading = padded s xs ∧
    EmbeddingPaths.Pin tape x.desc.input (JointFields.rowBits xs) := by
  have n := x.ready.1
  rw [raw,JointFields.rowSize] at n
  have sz : xs.length = s.k := by omega
  refine ⟨sz,?_,x.reading.input,x.recorded,raw⟩
  funext j
  unfold FrozenDecoder.vector padded
  split
  · next live =>
    have len : j.val < xs.length := by omega
    rw [List.getElem?_eq_getElem len,Option.getD_some]
    exact JointFields.input xs raw ⟨_,len⟩
  · rw [List.getElem?_eq_none (by omega)]; rfl

variable {src : Fin 336 → Source} {route : IndexedParser.SourceId}
  {tile : Fin 336} {rows : List Reading} {raw : List Bool}

theorem receipt (r : ReceiptLog.Received src route tape tile rows raw)
    (x : Located (src tile) a tape r.rs r.bs r.panels b g i)
    (fn : Functional tape) (clean : ¬ AuthenticatedGraph.Alias tape)
    (keep : OrdinaryCalls.Keeps tape db) (sub : db ⊆ tape)
    (xs : List Word) (bytes : x.reading.input.val = JointFields.rowBits xs)
    (j : DecodedProjection.Row (table (src tile) rows)) (live : j.val < (src tile).rows)
    (fits : (src tile).k ≤ 2^(src tile).width) (cap : (src tile).k ≤ 16384)
    (w : Index (src tile).width → Word) (grid u : ℕ) (q : Fin 8 → Norm)
    (left : Represents w grid (DecodedProjection.weight (table (src tile) rows) j))
    (cover : ∀ a, Covers (q a) (planes (DecodedProjection.weight (table (src tile) rows) j) a))
    (checked : FrozenDecoder.Test (src tile) x.reading j.val grid q u) :
    CausalEvaluation.Receipt route (fromBytes src) tape db
      ⟨(src tile).width,w,padded (src tile) xs⟩ u := by
  rw [← (words x xs bytes).2.1]
  have atRow : rows[ordinal (position b g i)]? = some x.reading := by
    conv => lhs; rw [← r.contents]
    exact x.atGlobal
  exact ReceiptLog.row r fn clean keep sub atRow j live fits cap w grid u q left cover checked

/-- Selection against the caller's slot, offset, request vector
and group prevents a different interpretation in a second pass. -/
theorem binding {other : Anchor} {ys : List Bytes} {zs : List (List Reading)}
    {model model' k : Digest} {expected : Fin 5 → Digest} {g' : Fin 32}
    {slot off slot' off' : Fin (2^32)} {tokens tokens' : List ℕ}
    (clean : ¬ FrozenRelease.Error src route tape)
    (x : Located s a tape rs bs groups b g i)
    (y : Located s other tape rs ys zs b g i)
    (caller : Bound tape x.item.context model (expected b) slot off g tokens)
    (again : Bound tape y.item.context model' k slot' off' g' tokens') :
    x.reading = y.reading ∧ model = model' ∧ expected b = k ∧ slot = slot' ∧
    off = off' ∧ g = g' ∧ tokens = tokens' := by
  have safe : ¬ AuthenticatedGraph.Alias tape := fun p => clean (.inl (.inl p))
  obtain ⟨eq,_,h⟩ := stable safe x y
  rw [← eq] at again
  exact ⟨h,RequestBindings.unique safe caller again⟩

end
end PositionOrder
