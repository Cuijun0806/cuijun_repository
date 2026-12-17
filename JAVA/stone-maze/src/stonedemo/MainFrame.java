package stonedemo;

import javax.swing.*;
import java.awt.event.KeyAdapter;
import java.awt.event.KeyEvent;
import java.io.BufferedWriter;
import java.io.FileWriter;

public class MainFrame extends JFrame {

    //文件路径
    private String imagePath = "stone-maze/src/image/";
    private String dataPath = "stone-maze/src/data/";

    //准备一个数组，用于存储图片色块：4行4列
    private int[][] imageDate ={
            {1,2,3,4},
            {5,6,7,8},
            {9,10,11,12},
            {13,14,15,0}
    };

    //准备一个数组，用于存储目标数字矩阵
    private int[][] targetImageDate ={
            {1,2,3,4},
            {5,6,7,8},
            {9,10,11,12},
            {13,14,15,0}
    };

    //定义两个整数，用于存储空白色块的位置
    private int row;
    private int col;
    //定义一个整数，表示步数
    private int step = 0;

    public MainFrame() {
        //初始化数字矩阵，打乱顺序
        shuffleImageDate();
        //初始化窗口大小等信息
        initFrame();
        //初始化图片色块，展示数字色块
        initImage();
        //初始化菜单栏
        initMenu();
        //给当前窗口绑定上下左右按键事件
        initKeyPressEvent();
        // 设置窗口显示
        this.setVisible(true);
    }

    private void initKeyPressEvent() {
        this.addKeyListener(new KeyAdapter() {
            @Override
            public void keyPressed(KeyEvent e) {
                //1.获取按键的ASCII码
                int keyCode = e.getKeyCode();
                //2.判断按键是否是上下左右
                switch (keyCode) {
                    case KeyEvent.VK_LEFT:
                        moveZero(Direction.LEFT);
                        break;
                    case KeyEvent.VK_RIGHT:
                        moveZero(Direction.RIGHT);
                        break;
                    case KeyEvent.VK_UP:
                        moveZero(Direction.UP);
                        break;
                    case KeyEvent.VK_DOWN:
                        moveZero(Direction.DOWN);
                        break;
                }
            }
        });
    }

    private void moveZero(Direction r) {
        try (BufferedWriter bw = new BufferedWriter(new FileWriter(dataPath+"data.txt", true))) {
            //1.判断按键是否是上下左右
            switch (r) {
            case LEFT:
                //2.将0移动到左方
                if (col > 0) {
                    //将0交换到左方
                    int temp = imageDate[row][col-1];
                    imageDate[row][col-1] = 0;
                    imageDate[row][col] = temp;
                    //更新空白色块的位置
                    col--;
                    //3.步数增加，只能放里面（过了if判断才算一步）
                    step++;
                    //写入data.txt文件中
                    bw.write("第"+step+"步："+"向左移动"+"\n");
                }
                break;
            case RIGHT:
                //2.将0移动到右方
                if (col < imageDate[row].length-1) {
                    //将0交换到右方
                    int temp = imageDate[row][col + 1];
                    imageDate[row][col + 1] = 0;
                    imageDate[row][col] = temp;
                    //更新空白色块的位置
                    col++;
                    //3.步数增加
                    step++;
                    //写入data.txt文件中
                    bw.write("第" + step + "步：" + "向右移动" + "\n");
                }
                break;
            case UP:
                //2.将0移动到上方
                if (row > 0) {
                    //将0交换到上方
                    int temp = imageDate[row-1][col];
                    imageDate[row-1][col] = 0;
                    imageDate[row][col] = temp;
                    //更新空白色块的位置
                    row--;
                    //3.步数增加
                    step++;
                    //写入data.txt文件中
                    bw.write("第"+step+"步："+"向上移动"+"\n");
                }
                break;
            case DOWN:
                //2.将0移动到下方
                if (row < imageDate.length-1) {
                    //将0交换到下方
                    int temp = imageDate[row+1][col];
                    imageDate[row+1][col] = 0;
                    imageDate[row][col] = temp;
                    //更新空白色块的位置
                    row++;
                    //3.步数增加
                    step++;
                    //写入data.txt文件中
                    bw.write("第"+step+"步："+"向下移动"+"\n");
                }

                break;
        }
        } catch (Exception e) {
            e.printStackTrace();
        }
        //刷新窗口
        updateImage();
    }

    private void updateImage() {
        //刷新窗口
        initImage();
    }

    //初始化窗口大小等信息
    private void initFrame() {
        this.setTitle("数字华容道 V1.0");
        // 窗口大小
        this.setSize(465, 575);
        // 窗口居中
        this.setLocationRelativeTo(null);
        // 窗口关闭时，程序退出
        this.setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        //设置窗口绝对布局为null
        this.setLayout(null);
    }

    private void initImage() {
        //清空窗口
        this.getContentPane().removeAll();

        //添加一个JLabel组件，用于展示步数
        JLabel stepLabel = new JLabel("当前移动步数：" + step);
        stepLabel.setBounds(10, 10, 100, 20);
        this.add(stepLabel);

        if (isSameArray(imageDate, targetImageDate)) {
            //1.设置游戏成功，如果成功，在窗口中间展示win.png图片
            JLabel winLabel = new JLabel();
            winLabel.setIcon(new ImageIcon(imagePath + "win.png"));
            winLabel.setBounds(100, 200, 200, 200);
            this.add(winLabel);
        }

        //1.展示一个行列矩阵的图片色块依次铺满窗口
        for (int i = 0; i < imageDate.length; i++) {
            for (int j = 0; j < imageDate[i].length; j++) {
                //2.创建一个JLabel组件，用于展示图片色块
                JLabel label = new JLabel();
                //3.设置图片
                label.setIcon(new ImageIcon(imagePath + imageDate[i][j]+".png"));
                //4.设置图片色块的位置
                label.setBounds(100 * j + 25, 80 + 100 * i, 100, 100);
                //6.将图片色块添加到窗口中
                this.add(label);
            }
        }

        //设置背景图片
        JLabel background = new JLabel();
        background.setIcon(new ImageIcon(imagePath + "background.png"));
        //设置背景图片的位置
        background.setBounds(0, -20, 465, 575);
        this.add(background);

        //刷新窗口
        this.repaint();
    }

    //判断是否当前数组是否与目标数组矩阵相同
    private boolean isSameArray(int[][] arr1, int[][] arr2) {
        //判断数组的元素是否相同
        for (int i = 0; i < arr1.length; i++) {
            for (int j = 0; j < arr1[i].length; j++) {
                if (arr1[i][j] != arr2[i][j]) {
                    return false;
                }
            }
        }
        //返回true
        return true;
    }

    private void initMenu() {
        //创建一个JMenuBar组件，用于展示菜单栏
        JMenuBar menuBar = new JMenuBar();
        //创建一个JMenu组件，用于展示菜单
        JMenu menu = new JMenu("系统");
        //创建一个JMenuItem组件，用于展示菜单项
        JMenuItem exitMenuItem = new JMenuItem("退出");
        menu.add(exitMenuItem);
        exitMenuItem.addActionListener(e -> {
            dispose();
        });
        //添加一个菜单项到菜单中，用于重新开始游戏
        JMenuItem restartMenuItem = new JMenuItem("重新开始");
        menu.add(restartMenuItem);
        restartMenuItem.addActionListener(e -> {
            //重新开始游戏
            shuffleImageDate();
            initImage();
        });
        //将菜单添加到菜单栏中
        menuBar.add(menu);
        //将菜单栏添加到窗口中
        this.setJMenuBar(menuBar);
    }

    private void shuffleImageDate() {
        for (int i = 0; i < imageDate.length; i++) {
            for (int j = 0; j < imageDate[i].length; j++) {
                int randomDate1 = (int) (Math.random() * imageDate.length);
                int randomDate2 = (int) (Math.random() * imageDate.length);
                int temp1 = imageDate[i][j];
                imageDate[i][j] = imageDate[randomDate1][randomDate2];
                imageDate[randomDate1][randomDate2] = temp1;
            }
        }
        //计算逆序数，判断是否可解，否则交换两个非零数字
        int inverseCount = 0;
        for (int i = 0; i < imageDate.length; i++) {
            for (int j = 0; j < imageDate[i].length; j++) {
                if (imageDate[i][j] != 0) {
                    for (int k = i; k < imageDate.length; k++) {
                        for (int l = (k == i ? j + 1 : 0); l < imageDate[k].length; l++) {
                            if (imageDate[k][l] != 0 && imageDate[k][l] < imageDate[i][j]) {
                                inverseCount++;
                            }
                        }
                    }
                }
            }
        }
        //判断是否可解
        if (inverseCount % 2 == 0) {
            //可解
        } else {
            OUT:
            for (int i = 0; i < imageDate.length - 1; i++) {
                for (int j = 0; j < imageDate[i].length; j++) {
                    if (imageDate[i][j] != 0 && imageDate[i+1][j] != 0) {
                        int temp = imageDate[i+1][j];
                        imageDate[i+1][j] = imageDate[i][j];
                        imageDate[i][j] = temp;
                        break OUT;
                    }
                }
            }
        }

        OUT:
        for (int i = 0; i < imageDate.length; i++) {
            for (int j = 0; j < imageDate[i].length; j++) {
                if (imageDate[i][j] == 0) {
                    //将空白色块的位置赋值给row和col变量
                    row = i;
                    col = j;
                    break OUT;//跳出二维数组的遍历
                }
            }
        }
    }

    //控制上下左右移动
    private void moveImage(int i, int j) {
        //1.判断是否可以移动
        if (i < 0 || i >= imageDate.length || j < 0 || j >= imageDate[i].length) {
            return;
        }
        imageDate[i][j] = imageDate[i][j];
        imageDate[i][j] = imageDate[i][j];
    }
}