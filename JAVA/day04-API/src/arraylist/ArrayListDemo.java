package arraylist;
//集合ArrayList的使用
//List集合和Set集合的区别:
//List集合可以重复添加元素，Set集合不能重复添加元素
import java.util.ArrayList;

public class ArrayListDemo {
    public static void main(String[] args) {
        //<>内部可以写任意类型，和集合的类型一致
        //List集合和Set集合的区别:
        //List集合可以重复添加元素，Set集合不能重复添加元素
        ArrayList<Integer> list = new ArrayList<>();
        //添加
        list.add(1);
        list.add(2);
        list.add(3);
        list.add(3);
        //查看
        System.out.println(list);
        System.out.println(list.get(2));
        //删除
        list.remove(1);
        System.out.println(list);
        //修改
        System.out.println(list.get(2));
        //set(index, newValue)把索引为index的元素修改为newValue
        list.set(2, 4);
        System.out.println(list);
    }
}
