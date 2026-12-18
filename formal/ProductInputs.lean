import MixInputs
import ProductRounds
import SuffixReplay

/-! Indexed product bytes, point challenge, round coordinates and terminal handoff. -/
namespace ProductInputs
open M31Tower (E16)
open FieldStream (Block Tape sample)
open WireOctets (view)
open ProductEvents (word polynomial)
open ProductStream (Result absorb draw)
open OpeningWire (Payload)
section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

def fields : ℕ → ByteArray → Option (List E16)
  | 0,b => if b.size = 0 then some [] else none
  | n+1,b => do
    let (a,t) ← SuffixStream.root b
    let z ← ChallengeFrames.read a.val
    return z :: (← fields n t)

theorem read {n : ℕ} {b : ByteArray} {vs : List E16} (ok : fields n b = some vs) :
    vs.length = n ∧ view b = OpeningWire.words vs := by
  induction n generalizing b vs with
  | zero =>
    rw [fields] at ok
    split at ok
    · rename_i h
      cases ok
      exact ⟨rfl,List.eq_nil_of_length_eq_zero (by rw [WireOctets.size,h,Nat.mul_zero])⟩
    · contradiction
  | succ n ih =>
    rw [fields] at ok
    simp only [bind,Option.bind_eq_some_iff] at ok
    obtain ⟨⟨a,t⟩,taken,z,parsed,zs,seen,eq⟩ := ok
    cases eq
    obtain ⟨count,wire⟩ := ih seen
    refine ⟨by rw [List.length_cons,count],?_⟩
    rw [SuffixStream.rooted taken,WireOctets.append,wire]
    change view a.val ++ OpeningWire.words zs = OpeningWire.bits z ++ OpeningWire.words zs
    exact congrArg (· ++ OpeningWire.words zs) (ChallengeFrames.wire parsed)

/-- Split off the small product prefix before reading individual field words. -/
def front (n : ℕ) (raw : ByteArray) : Option (Payload × ByteArray) := do
  let body ← SuffixStream.start raw
  let size := OpeningWire.count n * 64
  guard (size ≤ body.size)
  let vs ← fields (OpeningWire.count n) (body.extract 0 size)
  let p ← OpeningWire.parse vs
  return (p,body.extract size body.size)

theorem decoded {n : ℕ} {raw tail : ByteArray} {p : Payload}
    (ok : front n raw = some (p,tail)) :
    OpeningWire.decode n (view raw) = some (p,view tail) := by
  simp only [front,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨b,started,⟨⟩,room,vs,seen,p',parsed,eq⟩ := ok
  cases eq
  simp [guard] at room
  obtain ⟨header,cap⟩ := SuffixStream.started started
  obtain ⟨len,wire⟩ := read seen
  rw [OpeningWire.parsed parsed] at len wire
  rw [OpeningWire.fieldCount,OpeningWire.count,OpeningWire.count] at len
  have arity : p.pairs.length = n := by omega
  let t := b.extract (OpeningWire.count n * 64) b.size
  have split : view b = OpeningWire.words p.fields ++ view t := by
    rw [← wire,← WireOctets.append]
    exact congrArg view (SuffixStream.split b _ room).symm
  have size : (OpeningWire.words p.fields ++ view t).length / 8 = b.size := by
    rw [← split,WireOctets.size,Nat.mul_div_cancel_left _ (by decide)]
  have encoded : view raw = OpeningWire.encode p (view t) := by
    rw [header,WireOctets.append,SuffixReplay.header]
    simp only [OpeningWire.encode,size,split]
  rw [encoded]
  change OpeningWire.decode n (OpeningWire.encode p (view t)) = some (p,view t)
  rw [← arity]
  apply OpeningWire.decode_encode
  · rw [WireOctets.size,Nat.mul_mod_right]
  · rwa [size]

def next (label : ByteArray) (prev : Block) (n : ℕ) (l : Tape) : Option (E16 × Result) := do
  let (b,h,i,t) ← sample "sumcheck".toUTF8 label prev n ByteArray.empty l
  let z ← ChallengeFrames.read b
  return (z,h,i,t)

theorem drawn {label : ByteArray} {prev h : Block} {n i : ℕ} {l t : Tape} {z : E16}
    (ok : next label prev n l = some (z,h,i,t)) :
    draw "sumcheck".toUTF8 label (word z) prev n l = some (h,i,t) := by
  simp only [next,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨b,w,j,r⟩,taken,v,seen,eq⟩ := ok
  cases eq
  change ChallengeFrames.read b = some z at seen
  rw [ChallengeFrames.canonical seen] at taken
  exact ProductStream.drawn.mpr taken

def rounds : List (ByteArray × ByteArray) → Block → ℕ → Tape → Option (List E16 × Result)
  | [],h,n,l => some ([],h,n,l)
  | (a,b)::pairs,h,n,l => do
    let (u,i,r) ← absorb "data".toUTF8 "indexed-round".toUTF8 a h n l
    let (v,j,s) ← absorb "data".toUTF8 "indexed-round".toUTF8 b u i r
    let (z,w,k,t) ← next "indexed-coordinate".toUTF8 v j s
    let (zs,out) ← rounds pairs w k t
    return (z::zs,out)

theorem paired {pairs : List (ByteArray × ByteArray)} {zs : List E16} {h : Block}
    {n : ℕ} {l : Tape} {out : Result} (ok : rounds pairs h n l = some (zs,out)) :
    ProductStream.rounds pairs (zs.map word) h n l = some out := by
  induction pairs generalizing zs h n l with
  | nil =>
    rw [rounds] at ok
    cases ok
    rfl
  | cons pair pairs ih =>
    obtain ⟨a,b⟩ := pair
    rw [rounds] at ok
    simp only [bind,Option.bind_eq_some_iff] at ok
    obtain ⟨⟨u,i,r⟩,first,⟨v,j,s⟩,second,⟨z,w,k,t⟩,seen,⟨cs,res⟩,walk,eq⟩ := ok
    cases eq
    dsimp only at first second seen walk ⊢
    rw [List.map_cons,ProductStream.rounds]
    simp only [bind,Option.bind_eq_some_iff]
    exact ⟨(u,i,r),first,(v,j,s),second,(w,k,t),drawn seen,ih walk⟩

def run (p : Payload) (h : Block) (n : ℕ) (l : Tape) :
    Option (E16 × List E16 × Result) := do
  let (u,i,r) ← absorb "data".toUTF8 "indexed-polynomial".toUTF8 (polynomial p.q) h n l
  let (z,v,j,s) ← next "indexed-point".toUTF8 u i r
  let (zs,w,k,t) ← rounds (ProductRounds.pairs p.pairs) v j s
  let out ← absorb "data".toUTF8 "indexed-terminal".toUTF8 (word p.endValue) w k t
  return (z,zs,out)

theorem product {p : Payload} {h : Block} {n : ℕ} {l : Tape}
    {z : E16} {zs : List E16} {out : Result}
    (ok : run p h n l = some (z,zs,out)) :
    ProductStream.check (polynomial p.q) (word z) (ProductRounds.pairs p.pairs)
      (zs.map word) (word p.endValue) h n l = some out := by
  simp only [run,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨u,i,r⟩,q,⟨a,v,j,s⟩,point,⟨coords,w,k,t⟩,steps,res,last,eq⟩ := ok
  cases eq
  dsimp only at point steps last
  simp only [ProductStream.check,bind,Option.bind_eq_some_iff]
  exact ⟨(u,i,r),q,(v,j,s),drawn point,(w,k,t),paired steps,last⟩

def slices (lo hi pos : ℕ) (zs : List E16) : Option (List E16 × List E16 × List E16) :=
  if zs.length = lo+hi+pos then
    let tail := zs.drop lo
    some (zs.take lo,tail.take hi,tail.drop hi)
  else none

theorem lengths {lo hi pos : ℕ} {zs a b d : List E16} (ok : slices lo hi pos zs = some (a,b,d)) :
    a.length = lo ∧ b.length = hi ∧ d.length = pos ∧ (a++b)++d = zs := by
  unfold slices at ok
  split at ok
  · rename_i h
    cases ok
    simp only [List.length_take,List.length_drop,List.append_assoc,List.take_append_drop]
    exact ⟨min_eq_left (by omega),min_eq_left (by omega),by omega,trivial⟩
  · contradiction

/-- The suffix bytes are parsed separately, on the same opening. -/
def start (lo hi pos positions : ℕ) (raw : ByteArray) (prev : Block) (calls : Tape) := do
  let (vs,c,i,r) ← MixInputs.scan (MixStream.schedule lo (lo+hi) positions) prev 330 calls
  let (p,_) ← front (lo+hi+pos) raw
  let (z,zs,out) ← run p c i r
  let parts ← slices lo hi pos zs
  return (vs,c,i,r,z,parts,out)

theorem joined {lo hi pos positions : ℕ} {raw : ByteArray} {prev c : Block}
    {calls r : Tape} {i : ℕ} {vs a b d : List E16} {z : E16} {out : Result}
    (ok : start lo hi pos positions raw prev calls = some (vs,c,i,r,z,(a,b,d),out)) :
    a.length = lo ∧ b.length = hi ∧ d.length = pos ∧
    MixInputs.scan (MixStream.schedule a.length (a++b).length positions)
      prev 330 calls = some (vs,c,i,r) ∧
    ∀ (p : Payload) tail, OpeningWire.decode (lo+hi+pos) (view raw) = some (p,tail) →
      ProductStream.check (polynomial p.q) (word z) (ProductRounds.pairs p.pairs)
        (((a++b)++d).map word) (word p.endValue) c i r = some out := by
  simp only [start,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨xs,h,k,t⟩,mix,⟨payload,suffix⟩,head,⟨point,zs,res⟩,steps,slices',split,eq⟩ := ok
  cases eq
  dsimp only at steps split
  obtain ⟨u,v,w,all⟩ := lengths split
  refine ⟨u,v,w,by rw [List.length_append,u,v]; exact mix,?_⟩
  intro p tail dec
  rw [decoded head] at dec
  cases dec
  rw [all]
  exact product steps

end
end ProductInputs
