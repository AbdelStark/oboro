import FrozenDecoder

/-! OBIO v1, from the 16-byte header to the start of the compact PCS.
Model the fixed field prefix and the exact loop that advances the running sum. -/
namespace OpeningWire
open OracleAddress HashDependencies
open M31Tower (E16)
open JointInputs (History)
open ProductGrammar (Round)
open PointGrammar (Words)
open CausalEvaluation (Coordinates Product)
open DecodedProjection (Tile)
open TableShape (Assignment geometry)
noncomputable section
set_option maxHeartbeats 600000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512


open ExpansionMasks (octets)
open TranscriptHistory (u64)

def bits (z : E16) := List.ofFn (FieldDraw.wire z)

def words (vs : List E16) := vs.flatMap bits

theorem size (vs : List E16) : (words vs).length = vs.length * 512 := by
  induction vs with
  | nil => rfl
  | cons v vs ih =>
    change (bits v ++ words vs).length = _
    rw [List.length_append,ih,bits,List.length_ofFn,List.length_cons]
    omega

def field (l : List Bool) : Option E16 :=
  if h : l.length = 512 then FieldDraw.fromWire (fun i => l.get (Fin.cast h.symm i))
  else none

/-- Only consume canonical field words. Carry the remaining bits to the next reader. -/
def take : ℕ → List Bool → Option (List E16 × List Bool)
  | 0, l => some ([],l)
  | n+1, l => (field (l.take 512)).bind fun v =>
      (take n (l.drop 512)).map fun (vs,tail) => (v::vs,tail)

private theorem point (a : Digest) (h : (List.ofFn a).length = 512) :
    (fun i => (List.ofFn a).get (Fin.cast h.symm i)) = a := by
  funext i
  rw [List.get_eq_getElem,List.getElem_ofFn]
  rfl

theorem read (vs : List E16) (tail : List Bool) :
    take vs.length (words vs ++ tail) = some (vs,tail) := by
  induction vs with
  | nil => rfl
  | cons v vs ih =>
    change take (vs.length+1) ((bits v ++ words vs) ++ tail) = _
    have h : (bits v).length = 512 := List.length_ofFn
    have left := List.take_left (l₁ := bits v) (l₂ := words vs ++ tail)
    have right := List.drop_left (l₁ := bits v) (l₂ := words vs ++ tail)
    rw [h] at left right
    rw [List.append_assoc,take]
    have ok : field (bits v) = some v := by
      unfold field
      rw [dite_eq_left h]
      exact (congrArg FieldDraw.fromWire (point (FieldDraw.wire v) h)).trans (FieldDraw.wire_decode v)
    rw [left,right,ok,Option.bind_some,ih]
    rfl

theorem unique {v : E16} {s : List Bool} (ok : field s = some v) : s = bits v := by
  unfold field at ok
  split at ok
  · rename_i h
    rw [bits,FieldDraw.decode_wire ok]
    refine List.ext_get (h.trans List.length_ofFn.symm) fun i hi hi' => ?_
    rw [List.get_eq_getElem,List.get_eq_getElem,List.getElem_ofFn]
    rfl
  · contradiction

theorem consumed {n : ℕ} {l tail : List Bool} {vs : List E16}
    (ok : take n l = some (vs,tail)) : vs.length = n ∧ l = words vs ++ tail := by
  induction n generalizing l vs with
  | zero =>
    simp only [take,Option.some.injEq,Prod.mk.injEq] at ok
    obtain ⟨rfl,rfl⟩ := ok
    exact ⟨rfl,rfl⟩
  | succ n ih =>
    rw [take] at ok
    cases head : field (l.take 512) with
    | none => rw [head] at ok; contradiction
    | some v =>
      cases rest : take n (l.drop 512) with
      | none => rw [head,Option.bind_some,rest] at ok; contradiction
      | some pair =>
        obtain ⟨xs,more⟩ := pair
        simp only [head,Option.bind_some,rest,Option.map_some,Option.some.injEq,Prod.mk.injEq] at ok
        obtain ⟨rfl,rfl⟩ := ok
        obtain ⟨len,eq⟩ := ih rest
        refine ⟨by rw [List.length_cons,len],?_⟩
        change l = (bits v ++ words xs) ++ more
        rw [List.append_assoc,← unique head,← eq,List.take_append_drop]

def header (payloadBytes : ℕ) :=
  octets [79,66,73,79,1,0,0,0] ++ u64 payloadBytes

theorem headerSize (n : ℕ) : (header n).length = 128 := by
  rw [header,List.length_append,u64,List.length_ofFn]
  decide +kernel

structure Payload where
  q : Words
  pairs : List (E16 × E16)
  endValue : E16

def Payload.fields (p : Payload) :=
  List.ofFn p.q ++ p.pairs.flatMap (fun x => [x.1,x.2]) ++ [p.endValue]

def count (rounds : ℕ) := 29 + 2 * rounds + 1

theorem pairsLength (l : List (E16 × E16)) :
    (l.flatMap (fun x => [x.1,x.2])).length = 2 * l.length := by
  induction l with
  | nil => rfl
  | cons x l ih =>
    rw [List.flatMap_cons,List.length_append,ih,List.length_cons]
    simp only [List.length_cons,List.length_nil]
    omega

theorem fieldCount (p : Payload) : p.fields.length = count p.pairs.length := by
  rw [Payload.fields,List.length_append,List.length_append,List.length_ofFn,pairsLength]
  rfl

def split : List E16 → Option (List (E16 × E16) × E16)
  | [v] => some ([],v)
  | x::y::more => (split more).map fun (ps,v) => ((x,y)::ps,v)
  | _ => none

theorem split_pairs (ps : List (E16 × E16)) (v : E16) :
    split (ps.flatMap (fun x => [x.1,x.2]) ++ [v]) = some (ps,v) := by
  induction ps with
  | nil => rfl
  | cons x ps ih =>
    change split (x.1::x.2::(ps.flatMap _ ++ [v])) = _
    rw [split,ih]
    rfl

def parse (l : List E16) : Option Payload :=
  if h : (l.take 29).length = 29 then
    (split (l.drop 29)).map fun (ps,v) =>
      ⟨fun i => (l.take 29).get (Fin.cast h.symm i), ps, v⟩
  else none

private theorem fixed {l : List E16} (h : l.length = 29) :
    List.ofFn (fun i : Fin 29 => l.get (Fin.cast h.symm i)) = l := by
  apply List.ext_get (List.length_ofFn.trans h.symm)
  intro i hi hi'
  rw [List.get_eq_getElem,List.get_eq_getElem,List.getElem_ofFn]
  rfl

theorem read_payload (p : Payload) : parse p.fields = some p := by
  have front : p.fields.take 29 = List.ofFn p.q := by
    rw [Payload.fields,List.append_assoc]
    simpa only [List.length_ofFn] using List.take_left (l₁ := List.ofFn p.q)
        (l₂ := p.pairs.flatMap (fun x => [x.1,x.2]) ++ [p.endValue])
  have suffix : p.fields.drop 29 =
      p.pairs.flatMap (fun x => [x.1,x.2]) ++ [p.endValue] := by
    rw [Payload.fields,List.append_assoc]
    simpa only [List.length_ofFn] using List.drop_left (l₁ := List.ofFn p.q)
      (l₂ := p.pairs.flatMap (fun x => [x.1,x.2]) ++ [p.endValue])
  have len : (p.fields.take 29).length = 29 := by rw [front,List.length_ofFn]
  have first := List.ofFn_injective ((fixed len).trans front)
  rw [parse,dite_eq_left len,suffix,split_pairs,Option.map_some]
  change some (Payload.mk _ _ _) = _
  rw [first]

private theorem parsed_split {l : List E16} {ps : List (E16 × E16)} {v : E16}
    (ok : split l = some (ps,v)) : l = ps.flatMap (fun x => [x.1,x.2]) ++ [v] := by
  induction l using split.induct generalizing ps with
  | case1 x =>
    simp only [split,Option.some.injEq,Prod.mk.injEq] at ok
    obtain ⟨rfl,rfl⟩ := ok
    rfl
  | case2 x y more ih =>
    rw [split] at ok
    cases rest : split more with
    | none => rw [rest] at ok; contradiction
    | some pair =>
      obtain ⟨xs,u⟩ := pair
      simp only [rest,Option.map_some,Option.some.injEq,Prod.mk.injEq] at ok
      obtain ⟨rfl,rfl⟩ := ok
      rw [ih rest]
      rfl
  | case3 l one many =>
    cases l with
    | nil => change none = some (ps,v) at ok; contradiction
    | cons x l =>
      cases l with
      | nil => exact (one x rfl).elim
      | cons y l => exact (many x y l rfl).elim

theorem parsed {l : List E16} {p : Payload} (ok : parse l = some p) : l = p.fields := by
  unfold parse at ok
  split at ok
  · rename_i h
    cases rest : split (l.drop 29) with
    | none => rw [rest] at ok; contradiction
    | some pair =>
      obtain ⟨ps,u⟩ := pair
      simp only [rest,Option.map_some,Option.some.injEq] at ok
      subst p
      simp only [Payload.fields,fixed h,List.append_assoc,← parsed_split rest,List.take_append_drop]
  · contradiction

/-- All lengths in this reader are in bits except the declared little-endian extent. -/
def decode (n : ℕ) (l : List Bool) : Option (Payload × List Bool) :=
  let b := l.drop 128
  if b.length % 8 = 0 ∧ b.length / 8 < 2^64 ∧ l.take 128 = header (b.length / 8) then
    (take (count n) b).bind fun (fields,tail) => (parse fields).map fun p => (p,tail)
  else none

def encode (p : Payload) (tail : List Bool) :=
  let b := words p.fields ++ tail
  header (b.length / 8) ++ b

theorem partition {n : ℕ} {l tail : List Bool} {p : Payload} (ok : decode n l = some (p,tail)) :
    p.pairs.length = n ∧ l = encode p tail ∧ tail.length % 8 = 0 := by
  simp only [decode] at ok
  split at ok
  · rename_i h
    cases taken : take (count n) (l.drop 128) with
    | none => rw [taken] at ok; contradiction
    | some pair =>
      obtain ⟨xs,more⟩ := pair
      cases valid : parse xs with
      | none => rw [taken,Option.bind_some,valid] at ok; contradiction
      | some r =>
        simp only [taken,Option.bind_some,valid,Option.map_some,Option.some.injEq,Prod.mk.injEq] at ok
        obtain ⟨rfl,rfl⟩ := ok
        obtain ⟨len,eq⟩ := consumed taken
        rw [parsed valid] at eq len
        refine ⟨?_,?_,?_⟩
        · rw [fieldCount] at len
          unfold count at len
          omega
        · simp only [encode,← eq,← h.2.2,List.take_append_drop]
        · have alignment := h.1
          rw [eq,List.length_append,size] at alignment
          omega
  · contradiction

theorem decode_encode (p : Payload) (tail : List Bool) (aligned : tail.length % 8 = 0)
    (room : (words p.fields ++ tail).length / 8 < 2^64) :
    decode p.pairs.length (encode p tail) = some (p,tail) := by
  let body := words p.fields ++ tail
  have front := List.take_left (l₁ := header (body.length/8)) (l₂ := body)
  have rest := List.drop_left (l₁ := header (body.length/8)) (l₂ := body)
  rw [headerSize] at front rest
  have aligned' : body.length % 8 = 0 := by
    rw [show body = words p.fields ++ tail from rfl,List.length_append,size]
    omega
  change decode _ (header (body.length/8) ++ body) = _
  simp only [decode,rest]
  rw [ite_eq_left (And.intro aligned' (And.intro room front))]
  rw [← fieldCount p,show body = words p.fields ++ tail from rfl, read,Option.bind_some,read_payload]
  rfl

/-- The arithmetic loop uses a pair (g(0),g(2)), not a third free word. -/
def run (total : E16) (ps : List (E16 × E16)) (zs : List E16) : E16 :=
  (ps.zip zs).foldl (fun s t => ProductReplay.eval s t.1.1 t.1.2 t.2) total

inductive Events : List (E16 × E16) → List E16 → Digest → ℕ → History → Digest → ℕ → Prop where
  | done {c k} : Events [] [] c k [] c k
  | step {c k u h v w p q z zs ps used tail last j out m} :
      k+2 < 2^64 →
      (u : Address).val = (ProductGrammar.message c k p).wire →
      (v : Address).val = (ProductGrammar.message h (k+1) q).wire →
      FieldDraw.consume OracleAddress.wire .sumcheck ProductGrammar.label w (k+2) [] used =
        some (z,last,j,[]) →
      Events ps zs last j tail out m →
      Events ((p,q)::ps) (z::zs) c k ((u,h)::(v,w)::(used ++ tail)) out m

variable {ps : List (E16 × E16)} {zs : List E16} {log : History} {c out : Digest} {k m : ℕ}

theorem steps (ev : Events ps zs c k log out m) (total : E16) :
    ps.length = zs.length ∧ ProductGrammar.Sent log c k zs total (run total ps zs) out m := by
  induction ev generalizing total with
  | done => exact ⟨rfl,.done⟩
  | @step c k u h v w p q z zs ps used tail last j out m room x y draw _ ih =>
    obtain ⟨l,hl,hf,hs,hm⟩ := (FieldDraw.specification _).mp draw
    rw [List.append_nil] at hl
    subst l
    obtain ⟨len,rest⟩ := ih (ProductReplay.eval total p q z)
    refine ⟨by rw [List.length_cons,List.length_cons,len],?_⟩
    have left := (ProductGrammar.exact_word (prev := c) (k := k) u p).mpr ⟨by omega,x⟩
    have right := (ProductGrammar.exact_word (prev := h) (k := k+1) v q).mpr ⟨room,y⟩
    have round : Round .sumcheck ProductGrammar.label w (k+2) used z last j := ⟨hf,hs,hm⟩
    have hit := ProductGrammar.Sent.step left right round rest
    simp only [run,List.zip_cons_cons,List.foldl_cons] at hit ⊢
    exact hit

def start (q : Words) (z : E16) := ∑ i, q i * z^i.val

theorem value (q : Words) (z : E16) : start q z = (PointGrammar.polynomial q).eval z := by
  simp only [start,PointGrammar.polynomial,Polynomial.eval_finsetSum,Polynomial.eval_mul,
    Polynomial.eval_C,Polynomial.eval_pow,Polynomial.eval_X]

/-- The suffix passed on to the PCS begins exactly after the reported
value, even at the largest frozen shape. No bytes from it enter this sumcheck. -/
theorem product {d : Tile} (b : Coordinates d) {mixLog used : History}
    {prev h w last : Digest} {s j : ℕ} {u a : Address}
    {x : Assignment (geometry b.lo b.hi b.pos) d.positions}
    {raw tail : List Bool} {p : Payload}
    (readout : decode (d.low+d.high+d.pos) raw = some (p,tail))
    (streams : MixGrammar.Sent
      (MixGrammar.indexed b.lo.length (PointGrammar.errors (b.array 0))) x
      (MixGrammar.order (b.lo++b.hi).length d.positions) mixLog prev 330 c s)
    (room : s+1 < 2^64)
    (absorbed : u.val = (PointGrammar.message c s p.q).wire)
    (middle : PointGrammar.Middle (b.array x) p.q)
    (draw : FieldDraw.consume OracleAddress.wire .sumcheck PointGrammar.label h (s+1) [] used =
      some (b.z,last,j,[]))
    (events : Events p.pairs ((b.lo++b.hi)++b.pos) last j log out m)
    (space : m+1 < 2^64)
    (endMsg : a.val = (TerminalGrammar.message out m p.endValue).wire)
    (equal : OpeningReplay.Accepted
      (run (start p.q b.z) p.pairs ((b.lo++b.hi)++b.pos)) (b.factor x b.z) p.endValue) :
    raw = encode p tail ∧ raw.length = 128 + count (d.low+d.high+d.pos)*512 + tail.length ∧
    Product d prev
      (b.report (mixLog ++ (u,h)::(used ++ log) ++ [(a,w)]) p.endValue w (m+1)) := by
  obtain ⟨len,eq,_⟩ := partition readout
  refine ⟨eq,?_,?_⟩
  · rw [eq,encode]
    simp only [List.length_append,headerSize,size,fieldCount,len,Nat.add_assoc]
  obtain ⟨l,hl,hf,hs,hm⟩ := (FieldDraw.specification _).mp draw
  rw [List.append_nil] at hl
  subst l
  have info := (steps events (start p.q b.z)).2
  rw [value] at equal info
  exact Product.intro b mixLog used log c h w last out s j m u a p.endValue _ p.q x streams
    ((PointGrammar.exact _ _).mpr ⟨room,absorbed⟩) middle ⟨hf,hs,hm⟩ info ⟨space,endMsg⟩ equal

end
end OpeningWire
