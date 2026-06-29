// SPDX-License-Identifier: Apache-2.0
//
// =============================================================================
//  Sample.swift — the built-in fallback training text.
//
//  This is a collection of public-domain Shakespeare (a scene plus several
//  famous speeches and sonnets). A char-level model trained on it quickly learns
//  the *shape* of the text: line breaks, capitalised words after newlines,
//  "NAME:" speaker tags, punctuation, and short common words. That structural
//  mimicry — even before any word is spelled perfectly — is the clearest sign
//  that self-attention is doing its job.
//
//  The corpus is intentionally small so training finishes in seconds. Because
//  the model has far more parameters than this text has characters, it will
//  eventually *overfit* (memorise) — you will see the validation loss start to
//  rise even as the training loss keeps falling. That is expected, and is itself
//  a useful lesson (see the README). For results that *generalise*, train on a
//  larger file of your own:
//
//      swift run -c release MiniGPT my_text.txt
// =============================================================================

extension Corpus {
    /// Public-domain Shakespeare used when no input file is supplied.
    static let builtinSample = """
        First Citizen:
        Before we proceed any further, hear me speak.

        All:
        Speak, speak.

        First Citizen:
        You are all resolved rather to die than to famish?

        All:
        Resolved. resolved.

        First Citizen:
        First, you know Caius Marcius is chief enemy to the people.

        All:
        We know't, we know't.

        First Citizen:
        Let us kill him, and we'll have corn at our own price.
        Is't a verdict?

        All:
        No more talking on't; let it be done: away, away!

        Second Citizen:
        One word, good citizens.

        First Citizen:
        We are accounted poor citizens, the patricians good.
        What authority surfeits on would relieve us: if they
        would yield us but the superfluity, while it were
        wholesome, we might guess they relieved us humanely;
        but they think we are too dear: the leanness that
        afflicts us, the object of our misery, is as an
        inventory to particularise their abundance; our
        sufferance is a gain to them Let us revenge this with
        our pikes, ere we become rakes: for the gods know I
        speak this in hunger for bread, not in thirst for revenge.

        Second Citizen:
        Would you proceed especially against Caius Marcius?

        All:
        Against him first: he's a very dog to the commonalty.

        Second Citizen:
        Consider you what services he has done for his country?

        First Citizen:
        Very well; and could be content to give him good
        report fort, but that he pays himself with being proud.

        Second Citizen:
        Nay, but speak not maliciously.

        First Citizen:
        I say unto you, what he hath done famously, he did
        it to that end: though soft-conscienced men can be
        content to say it was for his country he did it to
        please his mother and to be partly proud; which he
        is, even till the altitude of his virtue.

        MENENIUS:
        There was a time when all the body's members
        Rebell'd against the belly, thus accused it:
        That only like a gulf it did remain
        I' the midst o' the body, idle and unactive,
        Still cupboarding the viand, never bearing
        Like labour with the rest, where the other instruments
        Did see and hear, devise, instruct, walk, feel,
        And, mutually participate, did minister
        Unto the appetite and affection common
        Of the whole body. The belly answer'd--

        First Citizen:
        Well, sir, what answer made the belly?

        MENENIUS:
        Sir, I shall tell you. With a kind of smile,
        Which ne'er came from the lungs, but even thus--
        For, look you, I may make the belly smile
        As well as speak--it tauntingly replied
        To the discontented members, the mutinous parts
        That envied his receipt; even so most fitly
        As you malign our senators for that
        They are not such as you.

        HAMLET:
        To be, or not to be, that is the question:
        Whether 'tis nobler in the mind to suffer
        The slings and arrows of outrageous fortune,
        Or to take arms against a sea of troubles
        And by opposing end them. To die: to sleep;
        No more; and by a sleep to say we end
        The heart-ache and the thousand natural shocks
        That flesh is heir to, 'tis a consummation
        Devoutly to be wish'd. To die, to sleep;
        To sleep: perchance to dream: ay, there's the rub;
        For in that sleep of death what dreams may come
        When we have shuffled off this mortal coil,
        Must give us pause.

        MACBETH:
        Tomorrow, and tomorrow, and tomorrow,
        Creeps in this petty pace from day to day
        To the last syllable of recorded time,
        And all our yesterdays have lighted fools
        The way to dusty death. Out, out, brief candle!
        Life's but a walking shadow, a poor player
        That struts and frets his hour upon the stage
        And then is heard no more: it is a tale
        Told by an idiot, full of sound and fury,
        Signifying nothing.

        JAQUES:
        All the world's a stage,
        And all the men and women merely players;
        They have their exits and their entrances,
        And one man in his time plays many parts,
        His acts being seven ages. At first the infant,
        Mewling and puking in the nurse's arms.
        Then the whining schoolboy, with his satchel
        And shining morning face, creeping like snail
        Unwillingly to school.

        Sonnet 18:
        Shall I compare thee to a summer's day?
        Thou art more lovely and more temperate:
        Rough winds do shake the darling buds of May,
        And summer's lease hath all too short a date:
        Sometime too hot the eye of heaven shines,
        And often is his gold complexion dimm'd;
        And every fair from fair sometime declines,
        By chance or nature's changing course untrimm'd.

        Sonnet 116:
        Let me not to the marriage of true minds
        Admit impediments. Love is not love
        Which alters when it alteration finds,
        Or bends with the remover to remove:
        O no! it is an ever-fixed mark
        That looks on tempests and is never shaken;
        It is the star to every wandering bark,
        Whose worth's unknown, although his height be taken.
        """
}
