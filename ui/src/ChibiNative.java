import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;
import java.nio.file.Path;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_INT;

/**
 * Ponte direta Java ↔ Rust via FFM (Project Panama): sem HTTP, sem JNI.
 * Carrega a cdylib e chama as funções da ABI C definidas em infer/src/lib.rs.
 */
final class ChibiNative implements AutoCloseable {
    private final Arena arena;
    private final MethodHandle hOpen;
    private final MethodHandle hClose;
    private final MethodHandle hGenerate;
    private final MethodHandle hFreeString;

    ChibiNative(String libPath) {
        try {
            arena = Arena.ofShared();
            SymbolLookup lookup = SymbolLookup.libraryLookup(Path.of(libPath), arena);
            Linker linker = Linker.nativeLinker();
            hOpen = linker.downcallHandle(
                    lookup.find("lynnq_open").orElseThrow(() -> new UnsatisfiedLinkError("lynnq_open")),
                    FunctionDescriptor.of(ADDRESS, ADDRESS));
            hClose = linker.downcallHandle(
                    lookup.find("lynnq_close").orElseThrow(() -> new UnsatisfiedLinkError("lynnq_close")),
                    FunctionDescriptor.ofVoid(ADDRESS));
            hGenerate = linker.downcallHandle(
                    lookup.find("lynnq_generate").orElseThrow(() -> new UnsatisfiedLinkError("lynnq_generate")),
                    FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS, JAVA_INT));
            hFreeString = linker.downcallHandle(
                    lookup.find("lynnq_free_string").orElseThrow(() -> new UnsatisfiedLinkError("lynnq_free_string")),
                    FunctionDescriptor.ofVoid(ADDRESS));
        } catch (RuntimeException e) {
            throw e;
        } catch (Exception e) {
            throw new RuntimeException("falha ao carregar " + libPath, e);
        }
    }

    MemorySegment open(String modelPath) {
        try (Arena call = Arena.ofConfined()) {
            MemorySegment cPath = call.allocateFrom(modelPath);
            MemorySegment engine = (MemorySegment) hOpen.invokeExact(cPath);
            if (engine.equals(MemorySegment.NULL)) {
                throw new IllegalStateException("lynnq_open retornou NULL");
            }
            return engine;
        } catch (Throwable t) {
            throw new RuntimeException("falha em lynnq_open", t);
        }
    }

    String generate(MemorySegment engine, String prompt, int maxTokens) {
        try (Arena call = Arena.ofConfined()) {
            MemorySegment cPrompt = call.allocateFrom(prompt);
            MemorySegment ptr = (MemorySegment) hGenerate.invokeExact(engine, cPrompt, maxTokens);
            if (ptr.equals(MemorySegment.NULL)) {
                throw new IllegalStateException("lynnq_generate retornou NULL");
            }
            try {
                // ADDRESS devolve segmento de tamanho 0; reinterpretar como ilimitado para ler C-string.
                return ptr.reinterpret(Long.MAX_VALUE).getString(0);
            } finally {
                hFreeString.invokeExact(ptr);
            }
        } catch (Throwable t) {
            throw new RuntimeException("falha em lynnq_generate", t);
        }
    }

    void closeEngine(MemorySegment engine) {
        if (engine == null || engine.equals(MemorySegment.NULL)) return;
        try {
            hClose.invokeExact(engine);
        } catch (Throwable t) {
            throw new RuntimeException("falha em lynnq_close", t);
        }
    }

    @Override
    public void close() {
        arena.close();
    }
}
