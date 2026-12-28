import java.awt.BorderLayout;
import java.awt.Color;
import java.awt.Component;
import java.awt.Dimension;
import java.awt.Font;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.event.ActionEvent;
import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.List;

import javax.swing.BorderFactory;
import javax.swing.Box;
import javax.swing.BoxLayout;
import javax.swing.JButton;
import javax.swing.JFrame;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JProgressBar;
import javax.swing.JScrollPane;
import javax.swing.JTextArea;
import javax.swing.JTextField;
import javax.swing.SwingConstants;
import javax.swing.SwingUtilities;
import javax.swing.SwingWorker;
import javax.swing.UIManager;
import javax.swing.WindowConstants;

/**
 * Protótipo curto de interface/fluxo da chibi-chan.
 * Swing + FFM (Panama) chamando a cdylib Rust diretamente (sem HTTP).
 *
 * Uso: ChibiUI <libchibi_infer.so> <model_path>
 *      ChibiUI --smoke <libchibi_infer.so> <model_path>
 */
public final class ChibiUI {
    private static final Color BG = new Color(0xF7F2F8);
    private static final Color CARD = Color.WHITE;
    private static final Color ACCENT = new Color(0xC45C8A);
    private static final Color USER_BG = new Color(0xF3D9E6);
    private static final Color ASSISTANT_BG = new Color(0xECE7F4);
    private static final Color MUTED = new Color(0x6B6470);

    private final ChibiNative nativeBridge;
    private final MemorySegment engine;

    private final JFrame frame = new JFrame("chibi-chan — protótipo");
    private final JPanel messages = new JPanel();
    private final JTextField input = new JTextField();
    private final JButton send = new JButton("Enviar");
    private final JLabel organLabel = new JLabel("conversa.nucleo");
    private final JLabel moodLabel = new JLabel("—");
    private final JLabel gestureLabel = new JLabel("—");
    private final JLabel memoryLabel = new JLabel("RAG: desligado (mock)");
    private final JProgressBar entropyBar = new JProgressBar(0, 100);
    private final JLabel statusLabel = new JLabel("pronto");
    private final FacePanel face = new FacePanel();

    ChibiUI(String libPath, String modelPath) {
        nativeBridge = new ChibiNative(libPath);
        engine = nativeBridge.open(modelPath);
        buildUi(modelPath);
        appendMessage("chibi-chan", "Oi! Sou um protótipo de interface. Falo por um mock em Rust chamado via FFM/Panama; a inferência real entra depois no mesmo contrato.", false);
        input.requestFocusInWindow();
    }

    private void buildUi(String modelPath) {
        frame.setDefaultCloseOperation(WindowConstants.DISPOSE_ON_CLOSE);
        frame.addWindowListener(new java.awt.event.WindowAdapter() {
            @Override public void windowClosed(java.awt.event.WindowEvent e) {
                nativeBridge.closeEngine(engine);
                nativeBridge.close();
            }
        });
        frame.setMinimumSize(new Dimension(760, 520));
        frame.setSize(920, 640);
        frame.setLocationRelativeTo(null);

        // Centro: histórico de mensagens
        messages.setLayout(new BoxLayout(messages, BoxLayout.Y_AXIS));
        messages.setBackground(BG);
        messages.setBorder(BorderFactory.createEmptyBorder(12, 12, 12, 12));
        JScrollPane scroll = new JScrollPane(messages);
        scroll.setBorder(null);
        scroll.getVerticalScrollBar().setUnitIncrement(16);

        // Sul: entrada
        JPanel inputBar = new JPanel(new BorderLayout(8, 0));
        inputBar.setBackground(CARD);
        inputBar.setBorder(BorderFactory.createEmptyBorder(10, 12, 10, 12));
        input.setFont(new Font(Font.SANS_SERIF, Font.PLAIN, 15));
        input.setBorder(BorderFactory.createCompoundBorder(
                BorderFactory.createLineBorder(new Color(0xD8CFD8)),
                BorderFactory.createEmptyBorder(8, 10, 8, 10)));
        send.setFont(new Font(Font.SANS_SERIF, Font.BOLD, 14));
        send.setForeground(Color.WHITE);
        send.setBackground(ACCENT);
        send.setFocusPainted(false);
        send.setBorder(BorderFactory.createEmptyBorder(8, 16, 8, 16));
        input.addActionListener(e -> onSend());
        send.addActionListener((ActionEvent e) -> onSend());
        inputBar.add(input, BorderLayout.CENTER);
        inputBar.add(send, BorderLayout.EAST);

        // Leste: estados (o que o runtime traduz para o Inochi)
        JPanel side = new JPanel();
        side.setLayout(new BoxLayout(side, BoxLayout.Y_AXIS));
        side.setBackground(CARD);
        side.setBorder(BorderFactory.createEmptyBorder(14, 14, 14, 14));
        side.setPreferredSize(new Dimension(260, 0));

        JLabel title = new JLabel("estado da chibi-chan");
        title.setFont(new Font(Font.SANS_SERIF, Font.BOLD, 15));
        title.setAlignmentX(Component.LEFT_ALIGNMENT);
        side.add(title);
        side.add(Box.createVerticalStrut(10));

        face.setAlignmentX(Component.LEFT_ALIGNMENT);
        face.setMaximumSize(new Dimension(230, 150));
        face.setPreferredSize(new Dimension(230, 150));
        side.add(face);
        side.add(Box.createVerticalStrut(12));

        side.add(sectionLabel("órgão ativo"));
        organLabel.setFont(new Font(Font.SANS_SERIF, Font.PLAIN, 13));
        organLabel.setAlignmentX(Component.LEFT_ALIGNMENT);
        side.add(organLabel);
        side.add(Box.createVerticalStrut(8));

        side.add(sectionLabel("sentimento"));
        moodLabel.setFont(new Font(Font.SANS_SERIF, Font.PLAIN, 13));
        moodLabel.setAlignmentX(Component.LEFT_ALIGNMENT);
        side.add(moodLabel);
        side.add(Box.createVerticalStrut(8));

        side.add(sectionLabel("movimento"));
        gestureLabel.setFont(new Font(Font.SANS_SERIF, Font.PLAIN, 13));
        gestureLabel.setAlignmentX(Component.LEFT_ALIGNMENT);
        side.add(gestureLabel);
        side.add(Box.createVerticalStrut(8));

        side.add(sectionLabel("entropia / autonomia"));
        entropyBar.setAlignmentX(Component.LEFT_ALIGNMENT);
        entropyBar.setStringPainted(true);
        entropyBar.setMaximumSize(new Dimension(230, 20));
        entropyBar.setValue(0);
        side.add(entropyBar);
        side.add(Box.createVerticalStrut(12));

        memoryLabel.setFont(new Font(Font.SANS_SERIF, Font.PLAIN, 12));
        memoryLabel.setForeground(MUTED);
        memoryLabel.setAlignmentX(Component.LEFT_ALIGNMENT);
        side.add(memoryLabel);
        side.add(Box.createVerticalGlue());

        statusLabel.setFont(new Font(Font.SANS_SERIF, Font.ITALIC, 12));
        statusLabel.setForeground(MUTED);
        statusLabel.setAlignmentX(Component.LEFT_ALIGNMENT);
        side.add(statusLabel);
        JLabel backend = new JLabel("backend: Rust via FFM (mock)");
        backend.setFont(new Font(Font.SANS_SERIF, Font.PLAIN, 11));
        backend.setForeground(MUTED);
        backend.setAlignmentX(Component.LEFT_ALIGNMENT);
        side.add(backend);
        String modelName = modelPath.isEmpty() ? "(nenhum)" : modelPath;
        JLabel modelLbl = new JLabel("modelo: " + shorten(modelName));
        modelLbl.setFont(new Font(Font.SANS_SERIF, Font.PLAIN, 11));
        modelLbl.setForeground(MUTED);
        modelLbl.setAlignmentX(Component.LEFT_ALIGNMENT);
        modelLbl.setToolTipText(modelName);
        side.add(modelLbl);

        JPanel sideWrap = new JPanel(new BorderLayout());
        sideWrap.setBackground(CARD);
        sideWrap.add(side, BorderLayout.CENTER);
        sideWrap.setPreferredSize(new Dimension(280, 0));

        frame.getContentPane().setBackground(BG);
        frame.add(scroll, BorderLayout.CENTER);
        frame.add(inputBar, BorderLayout.SOUTH);
        frame.add(sideWrap, BorderLayout.EAST);
    }

    private JLabel sectionLabel(String text) {
        JLabel lbl = new JLabel(text.toUpperCase());
        lbl.setFont(new Font(Font.SANS_SERIF, Font.BOLD, 10));
        lbl.setForeground(MUTED);
        lbl.setAlignmentX(Component.LEFT_ALIGNMENT);
        return lbl;
    }

    private static String shorten(String s) {
        return s.length() <= 30 ? s : "…" + s.substring(s.length() - 29);
    }

    private void onSend() {
        String text = input.getText().trim();
        if (text.isEmpty() || !send.isEnabled()) return;
        input.setText("");
        appendMessage("você", text, true);
        setBusy(true);
        new SwingWorker<String, Void>() {
            @Override protected String doInBackground() {
                return nativeBridge.generate(engine, text, 64);
            }
            @Override protected void done() {
                setBusy(false);
                try {
                    String json = get();
                    String reply = MiniJson.string(json, "reply");
                    String organ = MiniJson.string(json, "organ");
                    String mood = MiniJson.string(json, "sentimento");
                    String gesture = MiniJson.string(json, "movimento");
                    double entropy = MiniJson.number(json, "entropia");
                    appendMessage("chibi-chan", reply.isEmpty() ? "(sem resposta)" : reply, false);
                    organLabel.setText(organ.isEmpty() ? "—" : organ);
                    moodLabel.setText(mood.isEmpty() ? "—" : mood);
                    gestureLabel.setText(gesture.isEmpty() ? "—" : gesture);
                    entropyBar.setValue((int) Math.round(entropy * 100));
                    face.updateState(mood, gesture, entropy);
                } catch (Exception ex) {
                    appendMessage("sistema", "erro no runtime: " + ex.getMessage(), false);
                } finally {
                    input.requestFocusInWindow();
                }
            }
        }.execute();
    }

    private void setBusy(boolean busy) {
        send.setEnabled(!busy);
        input.setEnabled(!busy);
        statusLabel.setText(busy ? "chibi-chan está gerando…" : "pronto");
    }

    private void appendMessage(String who, String text, boolean user) {
        JTextArea bubble = new JTextArea(text);
        bubble.setLineWrap(true);
        bubble.setWrapStyleWord(true);
        bubble.setEditable(false);
        bubble.setFocusable(false);
        bubble.setFont(new Font(Font.SANS_SERIF, Font.PLAIN, 14));
        bubble.setForeground(new Color(0x2A2430));
        bubble.setBackground(user ? USER_BG : ASSISTANT_BG);
        bubble.setBorder(BorderFactory.createEmptyBorder(8, 10, 8, 10));
        bubble.setSize(new Dimension(420, Short.MAX_VALUE));
        bubble.setMaximumSize(new Dimension(480, Short.MAX_VALUE));

        JLabel author = new JLabel(who);
        author.setFont(new Font(Font.SANS_SERIF, Font.BOLD, 11));
        author.setForeground(MUTED);

        JPanel content = new JPanel();
        content.setLayout(new BoxLayout(content, BoxLayout.Y_AXIS));
        content.setOpaque(false);
        content.add(author);
        content.add(Box.createVerticalStrut(2));
        content.add(bubble);
        content.setMaximumSize(new Dimension(500, Short.MAX_VALUE));

        JPanel row = new JPanel(new BorderLayout());
        row.setOpaque(false);
        row.setBorder(BorderFactory.createEmptyBorder(4, 0, 4, 0));
        if (user) {
            row.add(Box.createHorizontalStrut(120), BorderLayout.WEST);
            row.add(content, BorderLayout.CENTER);
        } else {
            row.add(content, BorderLayout.CENTER);
            row.add(Box.createHorizontalStrut(120), BorderLayout.EAST);
        }
        row.setAlignmentX(Component.LEFT_ALIGNMENT);
        messages.add(row);
        messages.add(Box.createVerticalStrut(2));
        messages.revalidate();
        SwingUtilities.invokeLater(() -> {
            JScrollPane sp = (JScrollPane) SwingUtilities.getAncestorOfClass(JScrollPane.class, messages);
            if (sp != null) sp.getVerticalScrollBar().setValue(sp.getVerticalScrollBar().getMaximum());
        });
    }

    void show() {
        frame.setVisible(true);
    }

    /** Parede de estado desenhada à mão no lugar do Inochi2D nesta primeira etapa. */
    private static final class FacePanel extends JPanel {
        private String mood = "calma";
        private String gesture = "idle";

        FacePanel() {
            setOpaque(false);
            setPreferredSize(new Dimension(230, 150));
        }

        void updateState(String mood, String gesture, double entropy) {
            this.mood = mood == null || mood.isBlank() ? "calma" : mood;
            this.gesture = gesture == null || gesture.isBlank() ? "idle" : gesture;
            repaint();
        }

        @Override protected void paintComponent(Graphics g0) {
            super.paintComponent(g0);
            Graphics2D g = (Graphics2D) g0;
            g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
            int cx = getWidth() / 2;
            int cy = 68;
            int r = 52;
            Color skin = switch (mood) {
                case "animada" -> new Color(0xFFE0D6);
                case "triste", "pensativa" -> new Color(0xE9E2F2);
                default -> new Color(0xFBE8EE);
            };
            g.setColor(skin);
            g.fillOval(cx - r, cy - r, 2 * r, 2 * r);
            g.setColor(ACCENT);
            g.setStroke(new java.awt.BasicStroke(2f));
            g.drawOval(cx - r, cy - r, 2 * r, 2 * r);

            // olhos
            g.setColor(new Color(0x3B2A3E));
            g.fillOval(cx - 24, cy - 10, 7, 9);
            g.fillOval(cx + 17, cy - 10, 7, 9);

            // boca conforme o humor
            g.setStroke(new java.awt.BasicStroke(2.2f));
            if (mood.equals("animada")) {
                g.drawArc(cx - 16, cy + 2, 32, 20, 200, 140);
            } else if (mood.equals("triste") || mood.equals("pensativa")) {
                g.drawArc(cx - 14, cy + 18, 28, 16, 20, 140);
            } else {
                g.drawArc(cx - 13, cy + 8, 26, 12, 200, 140);
            }

            // "gesto": aceno simples
            if (gesture.equals("acenar")) {
                g.setColor(ACCENT);
                g.setStroke(new java.awt.BasicStroke(2.5f));
                g.drawArc(cx + r - 4, cy - 28, 26, 36, -60, 120);
                g.drawArc(cx + r - 12, cy - 24, 26, 36, -50, 110);
            } else if (gesture.equals("inclinar_cabeca")) {
                g.drawLine(cx - 30, cy + r + 6, cx + 30, cy + r + 6);
            }
        }
    }

    private static void smoke(String libPath, String modelPath) {
        try (ChibiNative bridge = new ChibiNative(libPath)) {
            MemorySegment eng = bridge.open(modelPath);
            try {
                System.out.println(bridge.generate(eng, "oi, tudo bem?", 64));
                System.out.println(bridge.generate(eng, "me fala de anime", 64));
            } finally {
                bridge.closeEngine(eng);
            }
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length >= 3 && args[0].equals("--smoke")) {
            smoke(args[1], args[2]);
            return;
        }
        if (args.length < 2) {
            System.err.println("uso: ChibiUI <libchibi_infer.so> <model_path>");
            System.exit(2);
        }
        UIManager.setLookAndFeel(UIManager.getCrossPlatformLookAndFeelClassName());
        SwingUtilities.invokeLater(() -> new ChibiUI(args[0], args[1]).show());
    }
}
