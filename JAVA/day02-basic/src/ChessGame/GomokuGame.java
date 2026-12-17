package ChessGame;

import javax.swing.*;
import java.awt.*;
import java.awt.event.*;

public class GomokuGame extends JFrame {
    private static final int BOARD_SIZE = 15;
    private static final int CELL_SIZE = 40;
    private static final int MARGIN = 30;
    private static final int PIECE_RADIUS = 15;

    private int[][] board;
    private boolean isBlackTurn;
    private boolean gameOver;
    private JLabel statusLabel;

    public GomokuGame() {
        setTitle("五子棋游戏");
        board = new int[BOARD_SIZE][BOARD_SIZE];
        isBlackTurn = true;
        gameOver = false;

        initializeUI();
    }

    private void initializeUI() {
        setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        setResizable(false);

        BoardPanel boardPanel = new BoardPanel();
        boardPanel.setPreferredSize(new Dimension(
            MARGIN * 2 + CELL_SIZE * (BOARD_SIZE - 1),
            MARGIN * 2 + CELL_SIZE * (BOARD_SIZE - 1)
        ));

        boardPanel.addMouseListener(new MouseAdapter() {
            @Override
            public void mouseClicked(MouseEvent e) {
                if (gameOver) return;

                int x = e.getX();
                int y = e.getY();

                int col = (x - MARGIN + CELL_SIZE / 2) / CELL_SIZE;
                int row = (y - MARGIN + CELL_SIZE / 2) / CELL_SIZE;

                if (col >= 0 && col < BOARD_SIZE && row >= 0 && row < BOARD_SIZE) {
                    if (board[row][col] == 0) {
                        board[row][col] = isBlackTurn ? 1 : 2;

                        if (checkWin(row, col)) {
                            gameOver = true;
                            statusLabel.setText((isBlackTurn ? "黑棋" : "白棋") + "获胜！点击重新开始");
                        } else {
                            isBlackTurn = !isBlackTurn;
                            statusLabel.setText((isBlackTurn ? "黑棋" : "白棋") + "回合");
                        }

                        boardPanel.repaint();
                    }
                }
            }
        });

        JButton restartButton = new JButton("重新开始");
        restartButton.addActionListener(e -> resetGame());

        statusLabel = new JLabel("黑棋回合", JLabel.CENTER);
        statusLabel.setFont(new Font("微软雅黑", Font.BOLD, 16));

        JPanel controlPanel = new JPanel(new BorderLayout());
        controlPanel.add(statusLabel, BorderLayout.CENTER);
        controlPanel.add(restartButton, BorderLayout.EAST);

        add(boardPanel, BorderLayout.CENTER);
        add(controlPanel, BorderLayout.SOUTH);

        pack();
        setLocationRelativeTo(null);
    }

    private boolean checkWin(int row, int col) {
        int player = board[row][col];
        int[][] directions = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};

        for (int[] dir : directions) {
            int count = 1;

            for (int i = 1; i < 5; i++) {
                int newRow = row + dir[0] * i;
                int newCol = col + dir[1] * i;
                if (newRow >= 0 && newRow < BOARD_SIZE &&
                    newCol >= 0 && newCol < BOARD_SIZE &&
                    board[newRow][newCol] == player) {
                    count++;
                } else {
                    break;
                }
            }

            for (int i = 1; i < 5; i++) {
                int newRow = row - dir[0] * i;
                int newCol = col - dir[1] * i;
                if (newRow >= 0 && newRow < BOARD_SIZE &&
                    newCol >= 0 && newCol < BOARD_SIZE &&
                    board[newRow][newCol] == player) {
                    count++;
                } else {
                    break;
                }
            }

            if (count >= 5) return true;
        }

        return false;
    }

    private void resetGame() {
        board = new int[BOARD_SIZE][BOARD_SIZE];
        isBlackTurn = true;
        gameOver = false;
        statusLabel.setText("黑棋回合");
        repaint();
    }

    private class BoardPanel extends JPanel {
        @Override
        protected void paintComponent(Graphics g) {
            super.paintComponent(g);

            g.setColor(new Color(220, 179, 92));
            g.fillRect(0, 0, getWidth(), getHeight());

            g.setColor(Color.BLACK);
            for (int i = 0; i < BOARD_SIZE; i++) {
                g.drawLine(MARGIN, MARGIN + i * CELL_SIZE,
                          MARGIN + (BOARD_SIZE - 1) * CELL_SIZE, MARGIN + i * CELL_SIZE);
                g.drawLine(MARGIN + i * CELL_SIZE, MARGIN,
                          MARGIN + i * CELL_SIZE, MARGIN + (BOARD_SIZE - 1) * CELL_SIZE);
            }

            int[][] stars = {{3, 3}, {3, 11}, {11, 3}, {11, 11}, {7, 7}};
            for (int[] star : stars) {
                g.fillOval(MARGIN + star[0] * CELL_SIZE - 3,
                          MARGIN + star[1] * CELL_SIZE - 3, 6, 6);
            }

            for (int row = 0; row < BOARD_SIZE; row++) {
                for (int col = 0; col < BOARD_SIZE; col++) {
                    if (board[row][col] != 0) {
                        int x = MARGIN + col * CELL_SIZE - PIECE_RADIUS;
                        int y = MARGIN + row * CELL_SIZE - PIECE_RADIUS;

                        if (board[row][col] == 1) {
                            g.setColor(Color.BLACK);
                        } else {
                            g.setColor(Color.WHITE);
                        }
                        g.fillOval(x, y, PIECE_RADIUS * 2, PIECE_RADIUS * 2);

                        g.setColor(Color.BLACK);
                        g.drawOval(x, y, PIECE_RADIUS * 2, PIECE_RADIUS * 2);
                    }
                }
            }
        }
    }

    public static void main(String[] args) {
        SwingUtilities.invokeLater(() -> {
            GomokuGame game = new GomokuGame();
            game.setVisible(true);
        });
    }
}